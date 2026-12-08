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

"""Unit tests for the LiteRT-LM import command."""

import email.message
import errno
import hashlib
import http
import http.server
import importlib
import os
import pathlib
import shutil
import struct
import threading
from unittest import mock
import urllib.error

from absl.testing import absltest
from absl.testing import parameterized
import click
from click import testing as click_testing
from click.testing import CliRunner
import flatbuffers

from litert_lm_builder import litertlm_header_schema_py_generated as schema
from litert_lm_cli import cli_helpers
from litert_lm_cli import huggingface_download
from litert_lm_cli import model

# Import 'import' subcommand dynamically to bypass Python keyword restriction.
import_cmd = importlib.import_module(
    "litert_lm_cli.commands.import"
)


def _make_kv(key: str, value: str) -> schema.KeyValuePairT:
  """Creates a string KeyValuePairT for test .litertlm section metadata."""
  return schema.KeyValuePairT(
      key=key,
      valueType=schema.VData.StringValue,
      value=schema.StringValueT(value),
  )


def _create_test_model(
    path: str, sections: list[tuple[int, str, bytes, int]]
) -> None:
  """Constructs a minimal valid .litertlm file for CLI sync testing."""
  sec_objs = []
  for data_type, model_type, payload, begin_offset in sections:
    sha = hashlib.sha256(payload).hexdigest()
    items = [_make_kv("sha256", sha)] + (
        [_make_kv("model_type", model_type)] if model_type else []
    )
    sec_objs.append(
        schema.SectionObjectT(
            items=items,
            dataType=data_type,
            beginOffset=begin_offset,
            endOffset=begin_offset + len(payload),
        )
    )
  root = schema.LiteRTLMMetaDataT(
      sectionMetadata=schema.SectionMetadataT(objects=sec_objs)
  )
  builder = flatbuffers.Builder(1024)
  builder.Finish(root.Pack(builder))
  fb_bytes = builder.Output()
  with open(path, "wb") as f:
    f.write(b"LITERTLM")
    f.write(struct.pack("<IIIIQ", 1, 9, 0, 0, 32 + len(fb_bytes)))
    f.write(fb_bytes)
    for _, _, payload, begin_offset in sections:
      if f.tell() < begin_offset:
        f.write(b"\0" * (begin_offset - f.tell()))
      f.write(payload)


def _http_error_fetcher(url: str, code: int):
  """Returns a range fetcher that fails with HTTP status `code`."""

  def fetcher(start_byte, end_byte, write_fn):
    del start_byte, end_byte, write_fn
    raise urllib.error.HTTPError(
        url, code, http.HTTPStatus(code).phrase, email.message.Message(), None
    )

  return fetcher


class ImportTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.temp_dir = self.create_tempdir()
    self.enter_context(
        mock.patch.object(
            model,
            "get_cli_base_dir",
            return_value=self.temp_dir.full_path,
            autospec=True,
        )
    )
    # Mock Model to use temp dir
    self.mock_model = mock.MagicMock()
    self.mock_model.model_path = os.path.join(
        self.temp_dir.full_path, "models", "model.litertlm"
    )
    os.makedirs(os.path.dirname(self.mock_model.model_path), exist_ok=True)
    self.mock_model.exists.side_effect = lambda: os.path.isfile(
        self.mock_model.model_path
    )

    def _from_model_id(model_id: str):
      self.mock_model.model_id = model_id
      return self.mock_model

    self.mock_from_model_id = self.enter_context(
        mock.patch.object(
            model.Model,
            "from_model_id",
            side_effect=_from_model_id,
            autospec=True,
        )
    )

  @mock.patch.object(cli_helpers, "resolve_model_file", autospec=True)
  @mock.patch.object(
      huggingface_download, "download_from_huggingface", autospec=True
  )
  def test_import_hf_success(self, mock_download, mock_resolve):
    mock_resolve.return_value = "model2.litertlm"
    fake_source = os.path.join(self.temp_dir.full_path, "fake_source")
    with open(fake_source, "w") as f:
      f.write("fake content")
    mock_download.return_value = fake_source

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        ["--from-huggingface-repo", "org/repo"],
    )

    self.assertEqual(result.exit_code, 0)
    mock_resolve.assert_called_once_with("org/repo", None)
    mock_download.assert_called_once_with(
        repo_id="org/repo", filename="model2.litertlm", token=None
    )
    self.assertTrue(os.path.exists(self.mock_model.model_path))
    with open(self.mock_model.model_path, "r") as f:
      self.assertEqual(f.read(), "fake content")

  @mock.patch.object(cli_helpers, "resolve_model_file", autospec=True)
  def test_import_resolve_error(self, mock_resolve):
    mock_resolve.side_effect = click.ClickException("Resolve failed")

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        ["--from-huggingface-repo", "org/repo"],
    )

    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("Resolve failed", result.output)
    mock_resolve.assert_called_once()

  @mock.patch.object(cli_helpers, "resolve_model_file", autospec=True)
  def test_import_resolve_abort(self, mock_resolve):
    mock_resolve.side_effect = click.Abort()

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        ["--from-huggingface-repo", "org/repo"],
    )

    self.assertNotEqual(result.exit_code, 0)
    mock_resolve.assert_called_once()

  @mock.patch.object(cli_helpers, "resolve_model_file", autospec=True)
  @mock.patch.object(
      huggingface_download, "download_from_huggingface", autospec=True
  )
  def test_import_hf_with_model_file(self, mock_download, mock_resolve):
    mock_resolve.return_value = "model2.litertlm"
    fake_source = os.path.join(self.temp_dir.full_path, "fake_source")
    with open(fake_source, "w") as f:
      f.write("fake content")
    mock_download.return_value = fake_source

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        ["--from-huggingface-repo", "org/repo", "model2.litertlm"],
    )

    self.assertEqual(result.exit_code, 0)
    mock_resolve.assert_not_called()
    mock_download.assert_called_once_with(
        repo_id="org/repo", filename="model2.litertlm", token=None
    )
    self.assertTrue(os.path.exists(self.mock_model.model_path))
    with open(self.mock_model.model_path, "r") as f:
      self.assertEqual(f.read(), "fake content")

  @mock.patch.object(cli_helpers, "resolve_model_file", autospec=True)
  @mock.patch.object(
      huggingface_download, "download_from_huggingface", autospec=True
  )
  def test_import_hf_with_model_file_and_import_as_model_id(
      self, mock_download, mock_resolve
  ):
    mock_resolve.return_value = "model2.litertlm"
    fake_source = os.path.join(self.temp_dir.full_path, "fake_source")
    with open(fake_source, "w") as f:
      f.write("fake content")
    mock_download.return_value = fake_source

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        ["--from-huggingface-repo", "org/repo", "model2.litertlm", "custom-id"],
    )

    self.assertEqual(result.exit_code, 0)
    mock_resolve.assert_not_called()
    mock_download.assert_called_once_with(
        repo_id="org/repo", filename="model2.litertlm", token=None
    )
    self.mock_from_model_id.assert_called_once_with("custom-id")
    self.assertTrue(os.path.exists(self.mock_model.model_path))
    with open(self.mock_model.model_path, "r") as f:
      self.assertEqual(f.read(), "fake content")

  @mock.patch.object(cli_helpers, "resolve_model_file", autospec=True)
  @mock.patch.object(
      huggingface_download, "download_from_huggingface", autospec=True
  )
  def test_import_creates_hard_link(self, mock_download, mock_resolve):
    mock_resolve.return_value = "model.litertlm"
    fake_source = os.path.join(self.temp_dir.full_path, "fake_source")
    with open(fake_source, "w") as f:
      f.write("hard link test content")
    mock_download.return_value = fake_source

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        ["--from-huggingface-repo", "org/repo"],
    )

    self.assertEqual(result.exit_code, 0)
    self.assertTrue(
        os.path.samefile(fake_source, self.mock_model.model_path),
        "Imported model should be a hard link to the source file.",
    )
    self.assertGreaterEqual(
        os.stat(self.mock_model.model_path).st_nlink,
        2,
        "Hard-linked file should have a link count of at least 2.",
    )

  def test_import_local_model_creates_hard_link(self):
    local_source = os.path.join(self.temp_dir.full_path, "local_model.litertlm")
    with open(local_source, "w") as f:
      f.write("local model content")

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        [local_source, "my-local-model"],
    )

    self.assertEqual(result.exit_code, 0)
    self.assertTrue(
        os.path.samefile(local_source, self.mock_model.model_path),
        "Imported local model should be a hard link to the source file.",
    )
    self.assertGreaterEqual(
        os.stat(self.mock_model.model_path).st_nlink,
        2,
    )

  def test_import_destination_already_exists_overwritten(self):
    # Pre-create the destination file with old content
    os.makedirs(os.path.dirname(self.mock_model.model_path), exist_ok=True)
    with open(self.mock_model.model_path, "w") as f:
      f.write("old stale content")

    new_source = os.path.join(self.temp_dir.full_path, "new_source.litertlm")
    with open(new_source, "w") as f:
      f.write("new updated content")

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        [new_source, "my-model"],
    )

    self.assertEqual(result.exit_code, 0)
    self.assertTrue(
        os.path.samefile(new_source, self.mock_model.model_path),
    )
    with open(self.mock_model.model_path, "r") as f:
      self.assertEqual(f.read(), "new updated content")

  def test_import_destination_same_file_noop(self):
    os.makedirs(os.path.dirname(self.mock_model.model_path), exist_ok=True)
    with open(self.mock_model.model_path, "w") as f:
      f.write("same file content")

    runner = CliRunner()
    result = runner.invoke(
        import_cmd.import_model,
        [self.mock_model.model_path, "my-model"],
    )

    self.assertEqual(result.exit_code, 0)
    with open(self.mock_model.model_path, "r") as f:
      self.assertEqual(f.read(), "same file content")

  def test_import_fallback_to_copy_on_os_error(self):
    local_source = os.path.join(
        self.temp_dir.full_path, "local_source.litertlm"
    )
    with open(local_source, "w") as f:
      f.write("copy fallback content")

    with mock.patch.object(
        os,
        "link",
        side_effect=OSError(errno.EXDEV, "Invalid cross-device link"),
    ) as mock_link:
      runner = CliRunner()
      result = runner.invoke(
          import_cmd.import_model,
          [local_source, "my-model"],
      )

      self.assertEqual(result.exit_code, 0)
      mock_link.assert_called_once()
      self.assertTrue(os.path.exists(self.mock_model.model_path))
      with open(self.mock_model.model_path, "r") as f:
        self.assertEqual(f.read(), "copy fallback content")
      self.assertEqual(os.stat(self.mock_model.model_path).st_nlink, 1)

  def _create_model_versions(self) -> tuple[str, str]:
    """Creates v1 and v2 models that share an unchanged weights section."""
    v1_path = os.path.join(self.temp_dir.full_path, "v1.litertlm")
    v2_path = os.path.join(self.temp_dir.full_path, "v2.litertlm")
    _create_test_model(
        v1_path,
        [(2, "", b"tokenizer_v1", 4096), (1, "weights", b"shared_w", 8192)],
    )
    _create_test_model(
        v2_path,
        [(2, "", b"tokenizer_v2_new", 4096), (1, "weights", b"shared_w", 8192)],
    )
    return v1_path, v2_path

  def _patch_hf_cache(self, path: str):
    return mock.patch.object(
        huggingface_download,
        "cached_file_path",
        return_value=pathlib.Path(path),
        autospec=True,
    )

  def _import_with_file_fetcher(
      self,
      remote_path: str,
      cli_args: list[str],
      free_bytes: list[int],
  ) -> tuple[click_testing.Result, mock.MagicMock]:
    """Runs `import_model` backed by `remote_path`."""
    file_fetcher = import_cmd.model_sync.create_file_range_fetcher(remote_path)
    with (
        mock.patch.object(
            import_cmd.model_sync,
            "create_range_fetcher",
            return_value=file_fetcher,
            autospec=True,
        ) as mock_create_fetcher,
        mock.patch.object(
            import_cmd.shutil,
            "disk_usage",
            side_effect=[mock.Mock(free=free) for free in free_bytes],
            autospec=True,
        ),
    ):
      result = CliRunner().invoke(import_cmd.import_model, cli_args)
    return result, mock_create_fetcher

  def _import_url_from_file(
      self,
      remote_path: str,
      extra_args: list[str],
      free_bytes: list[int],
      source_args: tuple[str, ...] = (
          "https://example.com/model.litertlm",
          "my-model",
      ),
  ) -> click_testing.Result:
    result, _ = self._import_with_file_fetcher(
        remote_path, [*source_args, *extra_args], free_bytes=free_bytes
    )
    return result

  @parameterized.named_parameters(
      ("q", "https://example.com/dir/gemma.litertlm?id=1", "gemma.litertlm"),
      ("root_fallback", "https://example.com/?id=1", "model.litertlm"),
      ("dot_fallback", "https://example.com/.", "model.litertlm"),
      ("dotdot_fallback", "https://example.com/dir/..?id=1", "model.litertlm"),
      ("http_scheme", "http://example.com/model.litertlm", "model.litertlm"),
  )
  def test_import_url_default_model_id(self, url: str, expected_id: str):
    _, v2_path = self._create_model_versions()
    result = self._import_url_from_file(
        v2_path, [], free_bytes=[1 << 40], source_args=(url,)
    )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertEqual(self.mock_model.model_id, expected_id)

  @parameterized.named_parameters(
      (
          "url_as_model_id",
          ["local.litertlm", "https://example.com/download?id=123"],
          "is a URL, not a model ID",
      ),
      (
          "url_with_hf_repo",
          [
              "--from-huggingface-repo",
              "org/repo",
              "https://example.com/model.litertlm",
              "my-model",
          ],
          "leave out --from-huggingface-repo",
      ),
      ("malformed_ipv6", ["http://[::1/model.litertlm"], "Invalid URL"),
      ("dot_id", ["local.litertlm", "."], "Invalid model ID '.'"),
      ("dotdot_id", ["local.litertlm", ".."], "Invalid model ID '..'"),
      ("empty_id", ["local.litertlm", ""], "Invalid model ID ''"),
      ("backslash_id", ["local.litertlm", "dir\\escape"], "Invalid model ID"),
  )
  def test_import_rejects_invalid_arguments(
      self, cli_args: list[str], expected_msg: str
  ):
    result = CliRunner().invoke(import_cmd.import_model, cli_args)
    self.assertEqual(result.exit_code, 2, msg=result.output)
    self.assertIn(expected_msg, result.output)

  def test_import_dry_run_for_new_and_existing_models(self):
    v1_path, v2_path = self._create_model_versions()
    v1_len = os.path.getsize(v1_path)
    v2_len = os.path.getsize(v2_path)

    # Remote URL when no model is downloaded yet: shows file size, no download.
    result = self._import_url_from_file(
        v2_path, ["--dry-run"], free_bytes=[]
    )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertIn("=== LiteRT-LM Import Dry Run ===", result.output)
    self.assertIn("FULL DOWNLOAD (no existing model)", result.output)
    self.assertIn(f"{v2_len} bytes", result.output)
    self.assertFalse(os.path.exists(self.mock_model.model_path))

    # Local file when no model exists yet, and when one already exists.
    result = CliRunner().invoke(
        import_cmd.import_model, [v1_path, "my-model", "--dry-run"]
    )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertIn("LINK / COPY (no existing model)", result.output)
    self.assertIn(f"{v1_len} bytes", result.output)
    self.assertFalse(os.path.exists(self.mock_model.model_path))

    missing_local = os.path.join(self.temp_dir.full_path, "missing.litertlm")
    result = CliRunner().invoke(
        import_cmd.import_model, [missing_local, "my-model", "--dry-run"]
    )
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("Source file not found", result.output)

    result = CliRunner().invoke(
        import_cmd.import_model,
        [self.temp_dir.full_path, "my-model", "--dry-run"],
    )
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("is a directory", result.output)

    # Remote URL when an existing model is downloaded: shows delta required.
    shutil.copyfile(v1_path, self.mock_model.model_path)
    result = self._import_url_from_file(
        v2_path, ["--dry-run"], free_bytes=[]
    )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertIn("DIFFERENTIAL SLICE UPDATE", result.output)
    self.assertIn("Bytes to Download:", result.output)
    self.assertEqual(os.path.getsize(self.mock_model.model_path), v1_len)

    # Remote URL with --dry-run and --force-full-download on existing model.
    result = self._import_url_from_file(
        v2_path, ["--dry-run", "--force-full-download"], free_bytes=[]
    )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertIn("FULL DOWNLOAD (replaces existing model)", result.output)
    self.assertIn(f"{v2_len} bytes", result.output)
    self.assertEqual(os.path.getsize(self.mock_model.model_path), v1_len)

    # Local file dry-run when an existing model is already present.
    result = CliRunner().invoke(
        import_cmd.import_model, [v2_path, "my-model", "--dry-run"]
    )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertIn("LINK / COPY (replaces existing model)", result.output)
    self.assertIn(f"{v2_len} bytes", result.output)
    self.assertEqual(os.path.getsize(self.mock_model.model_path), v1_len)

  def test_import_url_differential_workflow(self):
    v1_path, v2_path = self._create_model_versions()
    with open(v2_path, "rb") as f:
      v2_data = f.read()
    served_ranges: list[tuple[int, int]] = []

    class _RangeHandler(http.server.BaseHTTPRequestHandler):

      def do_GET(self):  # pylint: disable=invalid-name
        range_header = self.headers.get("Range")
        if range_header and range_header.startswith("bytes="):
          start_s, end_s = range_header[6:].split("-")
          start = int(start_s)
          end = min(int(end_s) if end_s else len(v2_data) - 1, len(v2_data) - 1)
          served_ranges.append((start, end))
          chunk = v2_data[start : end + 1]
          self.send_response(206)
          self.send_header(
              "Content-Range", f"bytes {start}-{end}/{len(v2_data)}"
          )
          self.send_header("Content-Length", str(len(chunk)))
          self.end_headers()
          self.wfile.write(chunk)
          return
        served_ranges.append((0, len(v2_data) - 1))
        self.send_response(200)
        self.send_header("Content-Length", str(len(v2_data)))
        self.end_headers()
        self.wfile.write(v2_data)

      def log_message(self, format, *args):  # pylint: disable=redefined-builtin
        pass

    server = http.server.HTTPServer(("127.0.0.1", 0), _RangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)
    url = f"http://127.0.0.1:{server.server_port}/model.litertlm"
    v1_len, v2_len = os.path.getsize(v1_path), len(v2_data)

    result = CliRunner().invoke(
        import_cmd.import_model, [url, "my-model", "--dry-run"]
    )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertIn("FULL DOWNLOAD (no existing model)", result.output)
    self.assertIn(f"{v2_len} bytes", result.output)
    self.assertFalse(os.path.exists(self.mock_model.model_path))

    result = CliRunner().invoke(import_cmd.import_model, [url, "my-model"])
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertIn("Successfully imported model to", result.output)
    self.assertIn("litert-lm run my-model", result.output)
    self.assertEqual(os.path.getsize(self.mock_model.model_path), v2_len)

    result = CliRunner().invoke(import_cmd.import_model, [url, "my-model"])
    self.assertEqual(result.exit_code, 0)
    self.assertIn("already up to date", result.output)

    shutil.copyfile(v1_path, self.mock_model.model_path)
    result = CliRunner().invoke(
        import_cmd.import_model, [url, "my-model", "--dry-run"]
    )
    self.assertEqual(result.exit_code, 0)
    self.assertIn("DIFFERENTIAL SLICE UPDATE", result.output)
    self.assertEqual(os.path.getsize(self.mock_model.model_path), v1_len)

    result = CliRunner().invoke(import_cmd.import_model, [url, "my-model"])
    self.assertEqual(result.exit_code, 0)
    self.assertIn("Updating model 'my-model' differentially", result.output)
    self.assertIn("Successfully updated model to", result.output)
    self.assertEqual(os.path.getsize(self.mock_model.model_path), v2_len)

    for local_before in (v1_path, v2_path):
      shutil.copyfile(local_before, self.mock_model.model_path)
      served_ranges.clear()
      result = CliRunner().invoke(
          import_cmd.import_model,
          [url, "my-model", "--force-full-download"],
      )
      self.assertEqual(result.exit_code, 0, msg=result.output)
      self.assertTrue(
          any(0 < s <= 4096 and e == v2_len - 1 for s, e in served_ranges)
      )

  def test_import_full_download_threshold_constant(self):
    v1_path, v2_path = self._create_model_versions()
    shutil.copyfile(v1_path, self.mock_model.model_path)

    with mock.patch.object(import_cmd, "_FULL_DOWNLOAD_THRESHOLD", 0.1):
      result = self._import_url_from_file(
          v2_path, ["--dry-run"], free_bytes=[]
      )
      self.assertEqual(result.exit_code, 0, msg=result.output)
      self.assertIn("FULL DOWNLOAD", result.output)

      result = self._import_url_from_file(
          v2_path, [], free_bytes=[1 << 40]
      )
      self.assertEqual(result.exit_code, 0, msg=result.output)
      self.assertIn("Downloading the whole model 'my-model'", result.output)

  def test_import_low_disk_space_and_deferred_model_dir(self):
    v1_path, v2_path = self._create_model_versions()
    v2_size = os.path.getsize(v2_path)
    with open(v1_path, "rb") as f:
      v1_data = f.read()

    # Fresh import with multi-level non-existent model_dir: insufficient space
    # checks the nearest existing ancestor, does not create model_dir, and does
    # not suggest `litert-lm delete`.
    model_dir = os.path.join(
        self.temp_dir.full_path, "missing", "models", "my-model"
    )
    self.mock_model.model_path = os.path.join(model_dir, "model.litertlm")
    self.assertFalse(os.path.exists(model_dir))

    with (
        mock.patch.object(
            import_cmd.model_sync,
            "create_range_fetcher",
            return_value=import_cmd.model_sync.create_file_range_fetcher(
                v2_path
            ),
            autospec=True,
        ),
        mock.patch.object(
            import_cmd.shutil,
            "disk_usage",
            return_value=mock.Mock(free=100),
            autospec=True,
        ) as mock_disk_usage,
    ):
      result = CliRunner().invoke(
          import_cmd.import_model,
          ["https://example.com/model.litertlm", "my-model"],
      )
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn("Insufficient disk space", result.output)
    self.assertIn("Free up disk space and try again.", result.output)
    self.assertNotIn("litert-lm delete", result.output)
    mock_disk_usage.assert_called_once_with(
        os.path.abspath(self.temp_dir.full_path)
    )
    self.assertFalse(os.path.exists(model_dir))

    # Remote fetch error also leaves no empty model directory behind.
    with mock.patch.object(
        import_cmd.model_sync,
        "create_range_fetcher",
        return_value=_http_error_fetcher(
            "https://example.com/missing.litertlm", 404
        ),
        autospec=True,
    ):
      result = CliRunner().invoke(
          import_cmd.import_model,
          ["https://example.com/missing.litertlm", "my-model"],
      )
    self.assertNotEqual(result.exit_code, 0)
    self.assertFalse(os.path.exists(model_dir))

    # A succeeding fresh import checks real disk_usage on the nearest existing
    # ancestor and creates the deferred model directory before writing.
    with mock.patch.object(
        import_cmd.model_sync,
        "create_range_fetcher",
        return_value=import_cmd.model_sync.create_file_range_fetcher(v1_path),
        autospec=True,
    ):
      result = CliRunner().invoke(
          import_cmd.import_model,
          ["https://example.com/model.litertlm", "my-model"],
      )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    with open(self.mock_model.model_path, "rb") as f:
      self.assertEqual(f.read(), v1_data)

    # Existing model on tight disk: neither differential update nor
    # --force-full-download deletes the existing model; both suggest deleting.
    for extra_args in ([], ["--force-full-download"]):
      with self.subTest(extra_args=extra_args):
        result = self._import_url_from_file(
            v2_path, extra_args, free_bytes=[v2_size - 1]
        )
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("Insufficient disk space", result.output)
        self.assertIn("litert-lm delete my-model", result.output)
        with open(self.mock_model.model_path, "rb") as f:
          self.assertEqual(f.read(), v1_data)

  @mock.patch.object(
      huggingface_download, "download_from_huggingface", autospec=True
  )
  def test_import_hf_sync_and_cache_management(self, mock_download):
    v1_path, v2_path = self._create_model_versions()
    v1_size = os.path.getsize(v1_path)
    with open(v2_path, "rb") as f:
      v2_data = f.read()
    cache_path = os.path.join(self.temp_dir.full_path, "cached.litertlm")
    hf_args = [
        "--from-huggingface-repo", "org/repo", "--huggingface-token",
        "hf_secret", "model.litertlm", "my-model",
    ]
    expected_url = "https://huggingface.co/org/repo/resolve/main/model.litertlm"

    with self._patch_hf_cache(cache_path):
      res, _ = self._import_with_file_fetcher(
          v2_path, [*hf_args, "--dry-run"], free_bytes=[]
      )
      self.assertEqual(res.exit_code, 0, msg=res.output)
      self.assertIn("FULL DOWNLOAD (no existing model)", res.output)
      self.assertIn(f"{len(v2_data)} bytes", res.output)

    shutil.copyfile(v1_path, cache_path)
    with self._patch_hf_cache(cache_path):
      res, mock_cf = self._import_with_file_fetcher(
          v2_path, [*hf_args, "--dry-run"], free_bytes=[]
      )
      self.assertEqual(res.exit_code, 0, msg=res.output)
      self.assertIn("LINK / COPY (cached Hugging Face model)", res.output)
      self.assertIn(f"{v1_size} bytes", res.output)
      mock_cf.assert_not_called()

    os.link(cache_path, self.mock_model.model_path)
    with self._patch_hf_cache(cache_path):
      res, mock_cf = self._import_with_file_fetcher(
          v2_path, [*hf_args, "--dry-run"], free_bytes=[]
      )
      self.assertEqual(res.exit_code, 0, msg=res.output)
      self.assertIn("DIFFERENTIAL SLICE UPDATE", res.output)
      self.assertEqual(mock_cf.call_args.args[0], expected_url)
      self.assertEqual(
          mock_cf.call_args.kwargs["headers"],
          {"Authorization": "Bearer hf_secret"},
      )

      res, _ = self._import_with_file_fetcher(
          v2_path, hf_args, free_bytes=[1 << 40]
      )
    self.assertEqual(res.exit_code, 0, msg=res.output)
    mock_download.assert_not_called()
    self.assertTrue(os.path.samefile(cache_path, self.mock_model.model_path))
    with open(cache_path, "rb") as f:
      self.assertEqual(f.read(), v2_data)

    shutil.copyfile(v1_path, cache_path)
    with self._patch_hf_cache(cache_path):
      res, _ = self._import_with_file_fetcher(
          v2_path, [*hf_args, "--force-full-download"], free_bytes=[1 << 40]
      )
    self.assertEqual(res.exit_code, 0, msg=res.output)
    self.assertEqual(res.output.count("Deleted cached model:"), 1)
    self.assertFalse(os.path.exists(cache_path))

    shutil.copyfile(v1_path, cache_path)
    with (
        self._patch_hf_cache(cache_path),
        mock.patch.object(
            import_cmd.model_sync,
            "create_range_fetcher",
            return_value=_http_error_fetcher(expected_url, 404),
            autospec=True,
        ),
    ):
      res = CliRunner().invoke(
          import_cmd.import_model, [*hf_args, "--force-full-download"]
      )
    self.assertNotEqual(res.exit_code, 0)
    self.assertTrue(os.path.exists(cache_path))

    res = CliRunner().invoke(
        import_cmd.import_model,
        [
            "--from-huggingface-repo",
            "org/repo",
            v1_path,
            "my-model",
            "--force-full-download",
        ],
    )
    self.assertNotEqual(res.exit_code, 0)
    self.assertIn("leave out --from-huggingface-repo", res.output)

  @parameterized.named_parameters(
      (
          "hf_404",
          ["--from-huggingface-repo", "org/repo", "gemma4", "--dry-run"],
          RuntimeError("sync failed with status NOT_FOUND (5): HTTP Error 404"),
          "File 'gemma4' not found in Hugging Face repo 'org/repo'",
          None,
      ),
      (
          "url_404",
          ["https://example.com/missing.litertlm", "my-model", "--dry-run"],
          RuntimeError("sync failed with status NOT_FOUND (5): HTTP Error 404"),
          "No model found at https://example.com/missing.litertlm",
          None,
      ),
      (
          "hf_401_no_token",
          ["--from-huggingface-repo", "org/repo", "m.litertlm", "--dry-run"],
          RuntimeError(
              "sync failed with status UNAUTHENTICATED (16): HTTP 401"
          ),
          "pass --huggingface-token or set the HF_TOKEN",
          None,
      ),
      (
          "hf_403_with_token",
          [
              "--from-huggingface-repo",
              "org/repo",
              "--huggingface-token",
              "hf_secret",
              "m.litertlm",
              "--dry-run",
          ],
          RuntimeError(
              "sync failed with status PERMISSION_DENIED (7): HTTP Error 403."
          ),
          "your token can access it",
          "hf_secret",
      ),
      (
          "hf_local_permission_denied",
          ["--from-huggingface-repo", "org/repo", "m.litertlm", "--dry-run"],
          RuntimeError(
              "sync failed with status PERMISSION_DENIED (7): Cannot open file"
          ),
          "Cannot open file",
          "HF_TOKEN",
      ),
      (
          "data_loss",
          ["https://example.com/model.litertlm", "my-model", "--dry-run"],
          RuntimeError(
              "sync failed with status DATA_LOSS (15): DATA_LOSS: Bad SHA-256"
          ),
          "Error: Bad SHA-256",
          "failed with status",
      ),
      (
          "os_error",
          ["https://example.com/model.litertlm", "my-model", "--dry-run"],
          OSError("Connection reset by peer"),
          "Error: Connection reset by peer",
          None,
      ),
      (
          "hf_link_401_no_token",
          [
              "https://huggingface.co/org/repo/resolve/main/model.litertlm",
              "my-model",
              "--dry-run",
          ],
          RuntimeError(
              "sync failed with status UNAUTHENTICATED (16): HTTP 401"
          ),
          "pass --huggingface-token or set the HF_TOKEN",
          None,
      ),
      (
          "hf_link_404",
          [
              "https://huggingface.co/org/repo/resolve/main/missing.litertlm",
              "my-model",
              "--dry-run",
          ],
          RuntimeError("sync failed with status NOT_FOUND (5): HTTP Error 404"),
          (
              "No model found at"
              " https://huggingface.co/org/repo/resolve/main/missing.litertlm"
          ),
          None,
      ),
  )
  def test_import_sync_error_messages(
      self,
      cli_args: list[str],
      error: Exception,
      expected_msg: str,
      forbidden_msg: str | None,
  ):
    with (
        mock.patch.object(
            import_cmd.model_sync, "create_range_fetcher", autospec=True
        ),
        mock.patch.object(
            import_cmd.model_sync,
            "plan_sync",
            side_effect=error,
            autospec=True,
        ),
    ):
      result = CliRunner().invoke(import_cmd.import_model, cli_args)
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn(expected_msg, result.output)
    if forbidden_msg:
      self.assertNotIn(forbidden_msg, result.output)

  @parameterized.named_parameters(
      (
          "blob_link_with_query",
          "https://huggingface.co/org/repo/blob/main/dir/model.litertlm?download=true",
          "https://huggingface.co/org/repo/resolve/main/dir/model.litertlm?download=true",
          True,
      ),
      (
          "www_blob_link",
          "https://www.huggingface.co/org/repo/blob/main/model.litertlm",
          "https://huggingface.co/org/repo/resolve/main/model.litertlm",
          True,
      ),
      (
          "dataset_blob_link",
          "https://huggingface.co/datasets/org/repo/blob/main/model.litertlm",
          "https://huggingface.co/datasets/org/repo/resolve/main/model.litertlm",
          True,
      ),
      (
          "other_host_passthrough",
          "https://example.com/org/repo/blob/main/model.litertlm",
          "https://example.com/org/repo/blob/main/model.litertlm",
          False,
      ),
      (
          "spoofed_host_passthrough",
          "https://huggingface.co.example.com/org/repo/blob/main/model.litertlm",
          "https://huggingface.co.example.com/org/repo/blob/main/model.litertlm",
          False,
      ),
      (
          "plain_http_passthrough",
          "http://huggingface.co/org/repo/resolve/main/model.litertlm",
          "http://huggingface.co/org/repo/resolve/main/model.litertlm",
          False,
      ),
  )
  def test_import_huggingface_file_link(
      self,
      link: str,
      download_url: str,
      expects_token: bool,
  ):
    _, v2_path = self._create_model_versions()
    result, mock_create_fetcher = self._import_with_file_fetcher(
        v2_path,
        [link, "my-model", "--huggingface-token", "hf_secret"],
        free_bytes=[1 << 40],
    )
    self.assertEqual(result.exit_code, 0, msg=result.output)
    self.assertEqual(mock_create_fetcher.call_args.args[0], download_url)
    self.assertEqual(
        mock_create_fetcher.call_args.kwargs["headers"],
        {"Authorization": "Bearer hf_secret"} if expects_token else None,
    )

  @parameterized.named_parameters(
      ("repo_page", "https://huggingface.co/org/repo"),
      ("tree_directory", "https://huggingface.co/org/repo/tree/main/dir"),
      (
          "nested_trailing_slash",
          "https://huggingface.co/org/repo/blob/main/dir/",
      ),
      (
          "empty_path_segment",
          "https://huggingface.co/org/repo/blob/main//model.litertlm",
      ),
  )
  def test_import_rejects_huggingface_non_file_page(self, url: str):
    result = click_testing.CliRunner().invoke(
        import_cmd.import_model, [url, "my-model"]
    )
    self.assertEqual(result.exit_code, 2, msg=result.output)
    self.assertIn("is a Hugging Face page, not a file", result.output)


if __name__ == "__main__":
  absltest.main()
