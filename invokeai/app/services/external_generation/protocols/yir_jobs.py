from __future__ import annotations

import io
import math
import threading
import time
import uuid
import weakref
from logging import Logger
from typing import Any

import requests
from PIL import Image
from PIL.Image import Image as PILImageType

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import ExternalProviderRequestError
from invokeai.app.services.external_generation.external_catalog_schema import CatalogProvider
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
)
from invokeai.app.services.external_generation.external_options import write_request_options
from invokeai.app.services.external_generation.protocols.base import ExternalProtocol, rate_limit_error
from invokeai.app.util.ssrf import UnsafeDownloadURLException, build_guarded_session
from invokeai.version import __version__

_REQUEST_TIMEOUT = 30
# A lost submission response is retried in place with the same Idempotency-Key, so Yir starts the job at most once.
_SUBMIT_ATTEMPTS = 3
_SUBMIT_RETRY_DELAY = 2.0
_POLL_INTERVAL = 3.0
# A job may fall back to another upstream channel after a failed attempt, so it can run longer than one provider call.
_POLL_TIMEOUT = 600.0
_DOWNLOAD_TIMEOUT = 60
_DOWNLOAD_MAX_BYTES = 64 * 1024 * 1024
# Nominal pixel area of each Yir resolution tier (about 1, 4 and 16 megapixels).
_RESOLUTION_AREAS = {"1K": 1024 * 1024, "2K": 2048 * 2048, "4K": 4096 * 4096}
_FAILURE_STATUSES = {"failed", "cancelled"}
# Lets Yir tell which integration a request comes from; it carries no user data.
_USER_AGENT = f"InvokeAI/{__version__}"


class YirJobsProtocol(ExternalProtocol):
    """Yir's job API: submit to `/v1/images/generations`, poll `/v1/jobs/{id}`, download `result.files[].url`.

    Yir routes each job to one of several upstream channels and falls back to another when an attempt fails. Every
    image model takes the same two size parameters, `aspect_ratio` and `resolution`, with the allowed values
    published per model; the catalog declares them as `allowed_aspect_ratios` and `resolution_presets`, so the
    request is built from the model's capabilities and the protocol needs no profile.
    """

    protocol_id = "yir_jobs"

    def __init__(self, app_config: InvokeAIAppConfig, logger: Logger, provider: CatalogProvider) -> None:
        super().__init__(app_config, logger, provider)
        # The Idempotency-Key of each request, kept while the request lives, so the service's retry of a rate-limited
        # submission sends the same key again.
        self._submission_keys: dict[int, str] = {}
        self._submission_keys_lock = threading.Lock()

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        self._ensure_configured("Yir")

        base_url = self._base_url()
        headers = {"Content-Type": "application/json", "User-Agent": _USER_AGENT}
        job = self._submit(f"{base_url}/v1/images/generations", headers, self._build_payload(request), request)
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise ExternalProviderRequestError("Yir job submission response is missing the job id")

        status = job.get("status")
        if status in _FAILURE_STATUSES:
            raise ExternalProviderRequestError(f"Yir job {job_id} {status}: {_job_error_message(job)}")
        if status != "succeeded":
            job = self._poll_job(base_url, headers, job_id)

        result = job.get("result")
        files = result.get("files") if isinstance(result, dict) else None
        urls = [file["url"] for file in files or [] if isinstance(file, dict) and isinstance(file.get("url"), str)]
        if not urls:
            raise ExternalProviderRequestError(f"Yir job {job_id} succeeded without downloadable images")

        return ExternalGenerationResult(
            images=[ExternalGeneratedImage(image=self._download_image(url)) for url in urls],
            provider_request_id=job_id,
            provider_metadata={"model": job.get("model"), "final_provider": job.get("final_provider")},
        )

    def _build_payload(self, request: ExternalGenerationRequest) -> dict[str, Any]:
        capabilities = request.model.capabilities
        parameters: dict[str, Any] = {}

        if capabilities.allowed_aspect_ratios:
            parameters["aspect_ratio"] = _closest_aspect_ratio(
                request.width, request.height, capabilities.allowed_aspect_ratios
            )

        presets = capabilities.resolution_presets or []
        resolutions = list(dict.fromkeys(preset.image_size for preset in presets))
        if resolutions:
            # A caller may send a preset's dimensions without its name, so the tier comes from the preset with those
            # dimensions; dimensions that match no preset take the tier nearest their pixel area.
            preset_resolution = next(
                (p.image_size for p in presets if (p.width, p.height) == (request.width, request.height)), None
            )
            parameters["resolution"] = (
                request.image_size
                if request.image_size in resolutions
                else preset_resolution or _resolution_for_area(request.width * request.height, resolutions)
            )

        if request.num_images > 1:
            parameters["n"] = request.num_images

        payload: dict[str, Any] = {
            "model": request.model.provider_model_id,
            "input": {"type": "text", "prompt": request.prompt},
            "parameters": parameters,
        }
        write_request_options(payload, request.declared_options, request.provider_options)
        return payload

    def _idempotency_key(self, request: ExternalGenerationRequest) -> str:
        """The request's Idempotency-Key: one per request object, forgotten when the request is collected (before its
        id can be reused)."""
        request_id = id(request)
        with self._submission_keys_lock:
            key = self._submission_keys.get(request_id)
            if key is None:
                key = str(uuid.uuid4())
                self._submission_keys[request_id] = key
                weakref.finalize(request, self._submission_keys.pop, request_id, None)
        return key

    def _submit(
        self, url: str, headers: dict[str, str], payload: dict[str, Any], request: ExternalGenerationRequest
    ) -> dict[str, Any]:
        """Submit the job. A transport error or a 5xx answer may have lost a job Yir already started, so the same
        submission is sent again with the same Idempotency-Key, which makes Yir return that job instead of starting
        another. A 429 is raised for the service to retry; no job exists for it yet."""
        # Yir replays a job only for the key it was submitted with, so every resend uses the credentials of the first
        # attempt, even if the key is changed meanwhile. A redirect is not followed: it would send the prompt and the
        # Idempotency-Key to another origin.
        request_kwargs: dict[str, Any] = {
            **self._auth_for(url, {**headers, "Idempotency-Key": self._idempotency_key(request)}),
            "allow_redirects": False,
        }
        failure = ""
        for attempt in range(1, _SUBMIT_ATTEMPTS + 1):
            try:
                response = requests.post(url, json=payload, timeout=_REQUEST_TIMEOUT, **request_kwargs)
            except requests.RequestException as exc:
                failure = self._scrub(exc)
            else:
                self._refuse_redirect(response)
                if response.status_code == 429:
                    raise rate_limit_error("Yir (job submission)", response)
                if response.status_code < 500:
                    return _job_from_response(response, "job submission")
                failure = self._scrub(f"status {response.status_code}: {_error_message(response)}")
            if attempt < _SUBMIT_ATTEMPTS:
                self._logger.warning("Yir job submission attempt %d failed, retrying: %s", attempt, failure)
                time.sleep(_SUBMIT_RETRY_DELAY * attempt)
        raise ExternalProviderRequestError(f"Yir job submission failed after {_SUBMIT_ATTEMPTS} attempts: {failure}")

    def _poll_job(self, base_url: str, headers: dict[str, str], job_id: str) -> dict[str, Any]:
        job_url = f"{base_url}/v1/jobs/{job_id}"
        deadline = time.monotonic() + _POLL_TIMEOUT

        while time.monotonic() < deadline:
            time.sleep(_POLL_INTERVAL)
            try:
                response = self._get(job_url, headers=headers, timeout=_REQUEST_TIMEOUT)
            except requests.RequestException as exc:
                # The job keeps running server-side, so a dropped poll is retried rather than abandoning it.
                self._logger.debug("Yir job %s poll failed: %s", job_id, self._scrub(exc))
                continue
            if response.status_code in (408, 429) or response.status_code >= 500:
                self._logger.debug("Yir job %s poll returned status %s", job_id, response.status_code)
                continue

            job = _job_from_response(response, "job polling")
            status = job.get("status")
            if status == "succeeded":
                return job
            if status in _FAILURE_STATUSES:
                raise ExternalProviderRequestError(f"Yir job {job_id} {status}: {_job_error_message(job)}")

        self._cancel_job(base_url, headers, job_id)
        raise ExternalProviderRequestError(f"Yir job {job_id} timed out after {_POLL_TIMEOUT:.0f}s")

    def _cancel_job(self, base_url: str, headers: dict[str, str], job_id: str) -> None:
        """Best effort: stop further fallback attempts of a job this provider no longer waits for."""
        try:
            response = self._post(f"{base_url}/v1/jobs/{job_id}/cancel", headers=headers, timeout=_REQUEST_TIMEOUT)
        except ExternalProviderRequestError as exc:
            self._logger.warning("Failed to cancel timed-out Yir job %s: %s", job_id, exc)
            return
        if not response.ok:
            self._logger.warning("Failed to cancel timed-out Yir job %s: status %s", job_id, response.status_code)

    def _download_image(self, url: str) -> PILImageType:
        try:
            with build_guarded_session() as session:
                response = session.get(url, timeout=_DOWNLOAD_TIMEOUT, stream=True, **self._auth_for(url))
                with response:
                    if not response.ok:
                        raise ExternalProviderRequestError(
                            f"Failed to download image from Yir (status {response.status_code})"
                        )
                    buffer = bytearray()
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        buffer.extend(chunk)
                        if len(buffer) > _DOWNLOAD_MAX_BYTES:
                            raise ExternalProviderRequestError(f"Yir image exceeds {_DOWNLOAD_MAX_BYTES} byte cap")
        except UnsafeDownloadURLException as exc:
            raise ExternalProviderRequestError("Yir returned an unsafe image URL") from exc
        except requests.RequestException as exc:
            # The exception text carries the signed result URL, which grants access to the image while it is valid,
            # and this message ends up in logs and the queue item's error.
            raise ExternalProviderRequestError(f"Failed to download image from Yir: {type(exc).__name__}") from None

        try:
            return _decode_image(bytes(buffer))
        except Exception as exc:
            raise ExternalProviderRequestError("Yir output was not a valid image") from exc


def _decode_image(data: bytes) -> PILImageType:
    image = Image.open(io.BytesIO(data))
    # Keep transparency instead of flattening it away.
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        return image.convert("RGBA")
    return image.convert("RGB")


def _job_from_response(response: requests.Response, operation: str) -> dict[str, Any]:
    if not response.ok:
        raise ExternalProviderRequestError(
            f"Yir {operation} failed with status {response.status_code}: {_error_message(response)}"
        )
    try:
        job = response.json()
    except ValueError as exc:
        raise ExternalProviderRequestError(f"Yir {operation} returned invalid JSON") from exc
    if not isinstance(job, dict):
        raise ExternalProviderRequestError(f"Yir {operation} response was not a JSON object")
    return job


def _error_message(response: requests.Response) -> str:
    """Yir errors arrive as {"error": {"code", "message"}, "request_id"}; keep the code and request id for support."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:500] or "no response body"
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return response.text[:500] or "no response body"
    message = f"{error.get('code', 'unknown error')}: {error.get('message', '')}".rstrip(": ")
    request_id = body.get("request_id")
    return f"{message} (request {request_id})" if request_id else message


def _job_error_message(job: dict[str, Any]) -> str:
    error = job.get("error")
    if not isinstance(error, dict):
        return "no error details"
    return f"{error.get('code', 'unknown error')}: {error.get('message', '')}".rstrip(": ")


def _closest_aspect_ratio(width: int, height: int, allowed: list[str]) -> str:
    """The allowed ratio nearest the requested one on a log scale, so portrait and landscape are treated alike."""
    target = math.log(max(width, 1) / max(height, 1))

    def distance(ratio: str) -> float:
        left, _, right = ratio.partition(":")
        if not (left.isdecimal() and right.isdecimal()) or int(left) == 0 or int(right) == 0:
            return math.inf
        return abs(math.log(int(left) / int(right)) - target)

    return min(allowed, key=distance)


def _resolution_for_area(area: int, resolutions: list[str]) -> str:
    """The tier nearest the requested pixel area on a log scale, among the tiers the model accepts."""
    known = [tier for tier in resolutions if tier in _RESOLUTION_AREAS]
    if not known:
        return resolutions[0]
    return min(known, key=lambda tier: abs(math.log(max(area, 1) / _RESOLUTION_AREAS[tier])))
