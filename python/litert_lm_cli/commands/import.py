# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Import subcommand for LiteRT-LM CLI."""

import contextlib
import os
import pathlib
import posixpath
import re
import shutil
import ssl
import textwrap
from typing import NamedTuple
import urllib.error
import urllib.parse
import urllib.request

import click

from litert_lm import model_sync
from litert_lm_cli import cli_helpers
from litert_lm_cli import common
from litert_lm_cli import help_formatter
from litert_lm_cli import huggingface_download
from litert_lm_cli import model


def download_experimental_model(
    *,
    model_id: str,
    user_agent: str,
    ssl_context: ssl.SSLContext | None = None,
) -> str:
  """Downloads an experimental model.

  Args:
    model_id: The unique ID of the experimental model to download.
    user_agent: The secret passcode (User-Agent) for authentication.
    ssl_context: The SSL context to use for the connection.

  Returns:
    The absolute path to the downloaded temporary model file.

  Raises:
    click.ClickException: If the download fails.
  """
  url = f"https://dl.google.com/litert-lm/experimental/{urllib.parse.quote(model_id)}/model.litertlm"

  req = urllib.request.Request(url, headers={"User-Agent": user_agent})

  try:
    with urllib.request.urlopen(req, context=ssl_context) as response:
      total_size = common.parse_total_size(response.getheader("Content-Length"))
      size_suffix = common.download_size_suffix(total_size)

      click.echo(f"Downloading {model_id!r}{size_suffix}...")

      format_progress = lambda pos: common.format_download_progress(
          pos, total_size
      )
      downloading_dir = pathlib.Path(model.get_cli_base_dir()) / "downloading"
      return str(
          common.stream_download(
              response,
              download_dir=downloading_dir,
              length=total_size,
              format_progress=format_progress,
          )
      )

  except urllib.error.URLError as e:
    raise click.ClickException(
        f"Failed to download model {model_id!r}: {e!r}"
    ) from e


def _link_or_copy(source: str, dest: str) -> None:
  """Links source to dest using a hard link, falling back to copy if needed.

  Args:
    source: The path to the source file.
    dest: The path to the destination file.

  Raises:
    FileNotFoundError: If the source file does not exist.
  """
  if not os.path.exists(source):
    raise FileNotFoundError(f"Source file not found: {source}")

  if os.path.lexists(dest):
    try:
      if os.path.exists(dest) and os.path.samefile(source, dest):
        return
    except OSError:
      pass
    os.remove(dest)

  try:
    os.link(source, dest)
  except OSError:
    shutil.copy(source, dest)


def _link_source(
    source: str,
    dest: str,
    *,
    model_file: str,
    user_agent: str | None,
    ssl_context: ssl.SSLContext | None = None,
) -> str | None:
  """Links the source file to dest using hard link, falling back to download if needed.

  If the source is a local file (equal to model_file) and is not found, and a
  user_agent is provided, it attempts to download it as an experimental model
  and then links it.

  Args:
    source: The resolved source path (might be HF downloaded file or local
      file).
    dest: The destination path to link to.
    model_file: The original model file argument (used for download ID).
    user_agent: The user agent for experimental model download.
    ssl_context: The SSL context to use for experimental download.

  Returns:
    The path to the temporary file if one was created and needs cleanup,
    otherwise None.

  Raises:
    click.ClickException: If the `source` file is not found and, if
      `user_agent` is provided, the attempt to download it as an experimental
      model also fails.
  """
  try:
    _link_or_copy(source, dest)
    return None
  except FileNotFoundError as e:
    if source == model_file and user_agent:
      downloaded_file = download_experimental_model(
          model_id=model_file,
          user_agent=user_agent,
          ssl_context=ssl_context,
      )
      try:
        _link_or_copy(downloaded_file, dest)
        return downloaded_file
      except BaseException:
        try:
          os.remove(downloaded_file)
        except OSError:
          pass
        raise
    raise click.ClickException(f"Source file not found: {source}") from e


_copy_source = _link_source  # For backward compatibility


def _finish_import(
    model_id: str, model_path: str, *, updated: bool = False
) -> None:
  """Prints the post-import status message."""
  verb = "updated" if updated else "imported"
  click.echo(
      click.style(f"Successfully {verb} model to {model_path}", fg="green")
  )
  click.echo(
      click.style(
          f"You can now run the model with 'litert-lm run {model_id}'",
          fg="green",
      )
  )


def _is_url(value: str) -> bool:
  """Returns True if `value` is an HTTP or HTTPS URL."""
  return value.lower().startswith(("http://", "https://"))


class _HuggingFaceLink(NamedTuple):
  """A link to a file in a Hugging Face repository."""

  repo: str
  download_url: str


_HUGGINGFACE_HOSTS = ("huggingface.co", "www.huggingface.co")
_HUGGINGFACE_NETLOCS = (
    *_HUGGINGFACE_HOSTS,
    "huggingface.co:443",
    "www.huggingface.co:443",
)


def _parse_huggingface_link(url: str) -> _HuggingFaceLink | None:
  """Parses a link to a file in a Hugging Face repository.

  Args:
    url: The URL to parse.

  Returns:
    A `_HuggingFaceLink` with the normalized repository ID and `/resolve/`
    download URL, or `None` if `url` uses a non-HTTPS scheme, a non-Hugging
    Face host or non-443 port, or a path that is not a `/blob/` or `/resolve/`
    file link (including trailing slashes or empty path segments).
  """
  parts = urllib.parse.urlsplit(url)
  segments = parts.path.split("/")
  repo_end = 4 if segments[1:2] in (["datasets"], ["spaces"]) else 3
  if (
      parts.scheme.lower() != "https"
      or parts.netloc.lower() not in _HUGGINGFACE_NETLOCS
      or len(segments) < repo_end + 3
      or segments[repo_end] not in ("blob", "resolve")
      or not all(segments[1:])
  ):
    return None
  segments[repo_end] = "resolve"
  return _HuggingFaceLink(
      repo="/".join(segments[1:repo_end]),
      download_url=urllib.parse.urlunsplit(
          parts._replace(netloc="huggingface.co", path="/".join(segments))
      ),
  )


# Fraction of changed section bytes at or above which the whole model is
# downloaded instead of only the changed sections.
_FULL_DOWNLOAD_THRESHOLD = 0.8


def _format_dry_run_summary(
    model_id: str,
    source: str,
    dest_path: str,
    action: str,
    size_bytes: int,
) -> str:
  """Formats a dry-run preview when not diffing against an existing model."""
  return (
      "=== LiteRT-LM Import Dry Run ===\n"
      f"Model ID:    {model_id}\n"
      f"Source:      {source}\n"
      f"Destination: {dest_path}\n"
      f"Action:      {action}\n"
      f"File Size:   {size_bytes} bytes"
      f"{common.download_size_suffix(size_bytes)}"
  )


def _nearest_existing_dir(path: str) -> str:
  """Returns `path` if it exists, otherwise its nearest existing ancestor."""
  current = os.path.abspath(path)
  while not os.path.exists(current):
    parent = os.path.dirname(current)
    if parent == current:
      break
    current = parent
  return current


def _check_disk_space(
    model_path: str,
    required_bytes: int,
    *,
    model_id: str,
    model_exists: bool,
) -> None:
  """Raises ClickException if free disk space is insufficient."""
  model_dir = os.path.dirname(model_path)
  free_bytes = shutil.disk_usage(_nearest_existing_dir(model_dir)).free
  if free_bytes >= required_bytes:
    return
  message = (
      f"Insufficient disk space in {model_dir}: {required_bytes} bytes"
      f"{common.download_size_suffix(required_bytes)} required,"
      f" {free_bytes} bytes{common.download_size_suffix(free_bytes)} available."
  )
  if model_exists:
    message += (
        f" Free up disk space, or run 'litert-lm delete {model_id}' first and"
        " try again."
    )
  else:
    message += " Free up disk space and try again."
  raise click.ClickException(message)


def _remove_cached_hf_copy(hf_cache_path: str) -> None:
  """Deletes a cached Hugging Face model file if it exists."""
  try:
    os.remove(hf_cache_path)
  except FileNotFoundError:
    return
  except OSError as e:
    raise click.ClickException(
        f"Failed to remove cached copy {hf_cache_path!r}: {e}"
    ) from e
  click.echo(f"Deleted cached model: {hf_cache_path!r}")


def _refresh_hf_cache_link(hf_cache_path: str, file_path: str) -> None:
  """Re-links an existing Hugging Face cache entry to an updated model file."""
  if not os.path.lexists(hf_cache_path):
    return
  with contextlib.suppress(OSError):
    os.remove(hf_cache_path)
    os.link(file_path, hf_cache_path)


_C_API_ERROR_RE = re.compile(
    r"\w+ failed with status (?P<code>\w+) \(\d+\): "
    r"(?:(?P=code): )?(?P<msg>.*)",
    re.DOTALL,
)


def _sync_error(
    error: Exception,
    *,
    source: str,
    huggingface_repo: str | None,
    huggingface_file: str | None,
    has_huggingface_token: bool,
) -> click.ClickException:
  """Converts a sync engine error into a user-facing ClickException."""
  message = str(error)
  match = _C_API_ERROR_RE.fullmatch(message)
  if not match:
    return click.ClickException(message)
  if match["code"] == "NOT_FOUND":
    if huggingface_repo and huggingface_file:
      return click.ClickException(
          f"File {huggingface_file!r} not found in Hugging Face repo"
          f" {huggingface_repo!r}. Check the repo ID and the file name (the"
          " argument after the repo)."
      )
    return click.ClickException(
        f"No model found at {source} (HTTP 404). Check the URL."
    )
  is_http_auth_error = match["code"] == "UNAUTHENTICATED" or (
      match["code"] == "PERMISSION_DENIED" and "HTTP Error 40" in match["msg"]
  )
  if huggingface_repo and is_http_auth_error:
    if has_huggingface_token:
      hint = (
          f"Check that Hugging Face repo {huggingface_repo!r} exists and that"
          " your token can access it. If the repo is gated, accept its terms"
          " on huggingface.co."
      )
    else:
      hint = (
          f"Check that Hugging Face repo {huggingface_repo!r} exists. If it is"
          " private or gated, pass --huggingface-token or set the HF_TOKEN"
          " environment variable."
      )
    return click.ClickException(f"{match['msg'].rstrip('.')}. {hint}")
  return click.ClickException(match["msg"])


@click.command(
    cls=help_formatter.ColorCommand,
    name="import",
    help=textwrap.dedent("""\
        Imports a model from a local path, URL, or HuggingFace hub.
        \b
        Examples:
          # Import from a local path
          litert-lm import ./model.litertlm my-model

          # Import from an HTTP/HTTPS URL
          litert-lm import https://example.com/model.litertlm my-model

          # Preview download size or differential update plan without downloading
          litert-lm import https://example.com/model.litertlm my-model --dry-run

          # Import from a HuggingFace repository
          litert-lm import --from-huggingface-repo org/repo model.litertlm my-model

          # Import and use the default model ID
          litert-lm import ./model.litertlm"""),
)
@common.huggingface_options
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help=(
        "Show the download size or differential update plan without"
        " downloading or modifying files."
    ),
)
@click.option(
    "--force-full-download",
    is_flag=True,
    default=False,
    help=(
        "Force a full download, ignoring existing model sections and deleting"
        " any cached Hugging Face copy."
    ),
)
@click.option(
    "--user-agent",
    hidden=True,
    envvar="LITERT_LM_USER_AGENT",
    default=None,
    help="""The user agent used to download experimental models.""",
)
@click.argument("model_file", required=False)
@click.argument("import_as_model_id", required=False)
def import_model(
    from_huggingface_repo: str | None,
    huggingface_token: str | None,
    dry_run: bool,
    force_full_download: bool,
    user_agent: str | None,
    model_file: str | None,
    import_as_model_id: str | None,
) -> None:
  """Imports a model from a local path, URL, or HuggingFace hub.

  Args:
    from_huggingface_repo: The HuggingFace repository ID.
    huggingface_token: HuggingFace API token.
    dry_run: Whether to only print the import or sync plan without downloading
      or modifying files.
    force_full_download: Whether to force a full download and delete any cached
      Hugging Face copy.
    user_agent: The user agent used to download experimental models (internal).
    model_file: The path in the repo (if from-huggingface-repo is set), a URL,
      or a local path.
    import_as_model_id: The model ID to store the model as. Defaults to the file
      name of MODEL_FILE.
  """
  temporary_file = None

  if not model_file and not from_huggingface_repo:
    raise click.UsageError("Missing argument 'MODEL_FILE'.")

  if import_as_model_id and _is_url(import_as_model_id):
    raise click.BadParameter(
        f"{import_as_model_id!r} is a URL, not a model ID. To import from a"
        " URL, pass it as the first argument and quote it, e.g.:"
        " litert-lm import 'https://example.com/model.litertlm' my-model",
        param_hint="'IMPORT_AS_MODEL_ID'",
    )
  if from_huggingface_repo and model_file and _is_url(model_file):
    raise click.BadParameter(
        f"{model_file!r} is a URL. With --from-huggingface-repo, MODEL_FILE is"
        " the file name in the repo. To import from a URL, leave out"
        " --from-huggingface-repo.",
        param_hint="'MODEL_FILE'",
    )

  huggingface_link = None
  if model_file and _is_url(model_file):
    try:
      url_parts = urllib.parse.urlsplit(model_file)
    except ValueError as e:
      raise click.BadParameter(
          f"Invalid URL {model_file!r}: {e}", param_hint="'MODEL_FILE'"
      ) from e
    huggingface_link = _parse_huggingface_link(model_file)
    if huggingface_link:
      model_file = huggingface_link.download_url
    elif (
        url_parts.hostname in _HUGGINGFACE_HOSTS
        and "/resolve/" not in url_parts.path
    ):
      raise click.BadParameter(
          f"{model_file!r} is a Hugging Face page, not a file. Copy the link"
          " of the .litertlm file from its page, or pass the repo ID with"
          " --from-huggingface-repo to choose a file.",
          param_hint="'MODEL_FILE'",
      )

  resolved_file = model_file or cli_helpers.resolve_model_file(
      from_huggingface_repo,
      huggingface_token,
  )

  is_url = bool(resolved_file and _is_url(resolved_file))

  if import_as_model_id is not None:
    effective_model_id = import_as_model_id
  elif is_url:
    url_basename = posixpath.basename(urllib.parse.urlsplit(resolved_file).path)
    effective_model_id = (
        "model.litertlm"
        if url_basename in ("", ".", "..")
        else url_basename
    )
  else:
    effective_model_id = os.path.basename(resolved_file)

  model_dir_name = model.model_id_dir_name(effective_model_id)
  if model_dir_name in ("", ".", "..") or "\\" in model_dir_name:
    raise click.BadParameter(
        f"Invalid model ID {effective_model_id!r}.",
        param_hint="'IMPORT_AS_MODEL_ID'",
    )

  model_obj = model.Model.from_model_id(effective_model_id)
  model_path = model_obj.model_path
  model_dir = os.path.dirname(model_path)

  ssl_context = None

  opts = model_sync.SyncOptions(
      full_download_threshold=_FULL_DOWNLOAD_THRESHOLD
  )

  hf_resolve_url = ""
  hf_cache_path = ""
  if from_huggingface_repo:
    quoted_filename = urllib.parse.quote(resolved_file, safe="/")
    hf_resolve_url = (
        "https://huggingface.co/"
        f"{from_huggingface_repo}/resolve/main/{quoted_filename}"
    )
    hf_cache_path = str(
        huggingface_download.cached_file_path(
            from_huggingface_repo, resolved_file
        )
    )
  # Only Hugging Face downloads get the token.
  hf_headers = None
  if (from_huggingface_repo or huggingface_link) and (
      huggingface_token is not None
  ):
    hf_headers = {"Authorization": f"Bearer {huggingface_token}"}
  # For error messages.
  huggingface_repo = (
      huggingface_link.repo if huggingface_link else from_huggingface_repo
  )
  huggingface_file = resolved_file if from_huggingface_repo else None

  hf_cache_hit = bool(hf_cache_path and os.path.isfile(hf_cache_path))
  use_sync = is_url or bool(
      from_huggingface_repo
      and (
          force_full_download
          or model_obj.exists()
          or (dry_run and not hf_cache_hit)
      )
  )
  if use_sync:
    source = hf_resolve_url if from_huggingface_repo else resolved_file
    local_base = (
        model_path if (model_obj.exists() and not force_full_download) else None
    )
    try:
      fetcher = model_sync.create_range_fetcher(
          source, headers=hf_headers, ssl_context=ssl_context
      )
      if dry_run:
        with model_sync.plan_sync(local_base, fetcher, opts) as plan:
          if local_base is not None:
            click.echo(plan.summary())
          else:
            action = (
                "FULL DOWNLOAD (replaces existing model)"
                if model_obj.exists()
                else "FULL DOWNLOAD (no existing model)"
            )
            click.echo(
                _format_dry_run_summary(
                    effective_model_id,
                    source,
                    model_path,
                    action,
                    plan.total_remote_size,
                )
            )
        return

      if local_base is not None:
        with model_sync.plan_sync(local_base, fetcher, opts) as plan:
          if plan.is_up_to_date:
            click.echo(
                click.style(
                    f"Model '{effective_model_id}' is already up to date.",
                    fg="green",
                )
            )
            return
          click.echo(plan.summary())
          required_bytes = plan.total_remote_size
          reuses_sections = plan.bytes_to_reuse > 0
        _check_disk_space(
            model_path,
            required_bytes,
            model_id=effective_model_id,
            model_exists=True,
        )
        os.makedirs(model_dir, exist_ok=True)
        if reuses_sections:
          click.echo(f"Updating model '{effective_model_id}' differentially...")
        else:
          click.echo(
              f"Downloading the whole model '{effective_model_id}' from"
              f" {source}..."
          )
        model_sync.update_model(local_base, model_path, fetcher, opts)
        if hf_cache_path:
          _refresh_hf_cache_link(hf_cache_path, model_path)
        _finish_import(effective_model_id, model_path, updated=True)
        return

      stale_hf_cache = (
          hf_cache_path if force_full_download and hf_cache_path else None
      )
      with model_sync.plan_sync(None, fetcher, opts) as plan:
        required_bytes = plan.total_remote_size
      _check_disk_space(
          model_path,
          required_bytes,
          model_id=effective_model_id,
          model_exists=model_obj.exists(),
      )
      os.makedirs(model_dir, exist_ok=True)
      click.echo(f"Downloading model '{effective_model_id}' from {source}...")
      model_sync.update_model(None, model_path, fetcher, opts)
      if stale_hf_cache:
        _remove_cached_hf_copy(stale_hf_cache)
      _finish_import(effective_model_id, model_path)
      return
    except (RuntimeError, OSError) as e:
      raise _sync_error(
          e,
          source=source,
          huggingface_repo=huggingface_repo,
          huggingface_file=huggingface_file,
          has_huggingface_token=huggingface_token is not None,
      ) from e

  if dry_run:
    if from_huggingface_repo:
      click.echo(
          _format_dry_run_summary(
              effective_model_id,
              hf_cache_path,
              model_path,
              "LINK / COPY (cached Hugging Face model)",
              os.path.getsize(hf_cache_path),
          )
      )
      return
    if os.path.isdir(resolved_file):
      raise click.ClickException(
          f"Source path is a directory, not a file: {resolved_file}"
      )
    if not os.path.exists(resolved_file):
      raise click.ClickException(f"Source file not found: {resolved_file}")
    action = (
        "LINK / COPY (replaces existing model)"
        if model_obj.exists()
        else "LINK / COPY (no existing model)"
    )
    click.echo(
        _format_dry_run_summary(
            effective_model_id,
            os.path.abspath(resolved_file),
            model_path,
            action,
            os.path.getsize(resolved_file),
        )
    )
    return

  if from_huggingface_repo:
    source = huggingface_download.download_from_huggingface(
        repo_id=from_huggingface_repo,
        filename=resolved_file,
        token=huggingface_token,
    )
  else:
    source = resolved_file
  os.makedirs(model_dir, exist_ok=True)

  try:
    temporary_file = _link_source(
        source,
        model_path,
        model_file=resolved_file,
        user_agent=user_agent,
        ssl_context=ssl_context,
    )
    _finish_import(effective_model_id, model_path)
  finally:
    if temporary_file is not None:
      try:
        os.remove(temporary_file)
      except OSError as e:
        click.echo(
            click.style(
                f"Failed to remove temporary file {temporary_file}: {e!r}",
                fg="yellow",
            )
        )


def register(cli: click.Group) -> None:
  """Registers the import command."""
  cli.add_command(import_model)
