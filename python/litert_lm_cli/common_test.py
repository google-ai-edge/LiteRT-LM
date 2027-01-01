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

import http.client
import http.server
import io
import os
import pathlib
import threading
from unittest import mock
import urllib.error
import urllib.request

from absl.testing import absltest
from absl.testing import parameterized
import click
from click.testing import CliRunner

from litert_lm_cli import common


class CommonTest(parameterized.TestCase):

  @parameterized.named_parameters(
      ('zero_bytes', 0, '0B'),
      ('half_kib', 512, '512B'),
      ('almost_kib', 1023, '1023B'),
      ('one_kib', 1024, '1.0KiB'),
      ('one_and_half_kib', 1536, '1.5KiB'),
      ('one_mib', 1048576, '1.0MiB'),
      ('one_gib', 1073741824, '1.0GiB'),
      ('one_tib', 1099511627776, '1.0TiB'),
      ('one_pib', 1125899906842624, '1.0PiB'),
      ('exceed_pib', 1125899906842624 * 1024, '1024.0PiB'),
  )
  def test_size_string_from_bytes(self, size_in_bytes, expected):
    # pylint: disable=protected-access
    self.assertEqual(common._size_string_from_bytes(size_in_bytes), expected)

  @parameterized.named_parameters(
      ('none_size', None, ''),
      ('valid_size', 1024, ' (1.0KiB)'),
  )
  def test_download_size_suffix(self, total_size, expected):
    self.assertEqual(common.download_size_suffix(total_size), expected)

  @parameterized.named_parameters(
      ('with_total_50_pct', 50, 100, '50%'),
      ('with_total_0_pct', 0, 100, '0%'),
      ('no_total_half_kib', 500, None, '0.5 KiB'),
      ('no_total_one_kib', 1024, None, '1.0 KiB'),
      ('no_total_one_mib_kib', 1048576, None, '1024.0 KiB'),
      ('no_total_one_mib', 1048577, None, '1.0 MiB'),
  )
  def test_format_download_progress(
      self, current_pos_bytes, total_size, expected
  ):
    self.assertEqual(
        common.format_download_progress(current_pos_bytes, total_size), expected
    )

  @parameterized.named_parameters(
      ('valid_int', '12345', 12345),
      ('none_input', None, None),
      ('invalid_str', 'invalid', None),
  )
  def test_parse_total_size(self, content_length, expected):
    self.assertEqual(common.parse_total_size(content_length), expected)

  @parameterized.named_parameters(
      ('none_cache', None, ''),
      ('disk_cache', 'disk', ''),
      ('memory_cache', 'memory', ':memory'),
      ('no_cache', 'no', ':nocache'),
  )
  def test_cache_dir_value_from_cache_mode(self, cache, expected):
    self.assertEqual(common.cache_dir_value_from_cache_mode(cache), expected)

  def test_cache_dir_value_from_cache_mode_invalid(self):
    with self.assertRaises(ValueError):
      common.cache_dir_value_from_cache_mode('invalid')

  @parameterized.named_parameters(
      ('none_cache', None),
      ('disk_cache', 'disk'),
  )
  def test_cache_dir_value_from_cache_mode_uses_model_dir(self, cache):
    model_path = self.create_tempfile('model.litertlm', content='m').full_path
    self.assertEqual(
        common.cache_dir_value_from_cache_mode(cache, model_path),
        os.path.dirname(model_path),
    )

  def test_cache_dir_value_from_cache_mode_read_only_model_dir(self):
    model_path = self.create_tempfile('model.litertlm', content='m').full_path
    with mock.patch.object(common.os, 'access', return_value=False):
      self.assertEqual(
          common.cache_dir_value_from_cache_mode('disk', model_path), ''
      )

  def test_cache_dir_value_from_cache_mode_no_room_for_model_copy(self):
    model_path = self.create_tempfile('model.litertlm', content='m').full_path
    with mock.patch.object(
        common.shutil, 'disk_usage', return_value=mock.Mock(free=0)
    ):
      self.assertEqual(
          common.cache_dir_value_from_cache_mode('disk', model_path), ''
      )

  @parameterized.named_parameters(
      ('memory_cache', 'memory', ':memory'),
      ('no_cache', 'no', ':nocache'),
  )
  def test_cache_dir_value_from_cache_mode_ignores_model_path(
      self, cache, expected
  ):
    model_path = self.create_tempfile('model.litertlm', content='m').full_path
    self.assertEqual(
        common.cache_dir_value_from_cache_mode(cache, model_path), expected
    )


class CommonInferenceOptionsTest(parameterized.TestCase):

  def test_enable_speculative_decoding_removed(self):
    @click.command()
    @common.common_inference_options
    def dummy_cmd(**kwargs):
      self.assertNotIn('enable_speculative_decoding', kwargs)

    runner = CliRunner()

    result = runner.invoke(dummy_cmd, ['--enable-speculative-decoding', 'true'])
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn(
        "No such option '--enable-speculative-decoding'", result.output
    )

    result = runner.invoke(dummy_cmd, [])
    self.assertEqual(result.exit_code, 0, result.output)

  def test_speculative_decoding_options(self):
    @click.command()
    @common.common_inference_options
    def dummy_cmd(**kwargs):
      click.echo(f"speculative_decoding: {kwargs.get('speculative_decoding')}")

    runner = CliRunner()

    # Flag mode (no value) is "on".
    result = runner.invoke(dummy_cmd, ['--speculative-decoding'])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('speculative_decoding: on', result.output)

    for value, expected in (
        ('on', 'on'),
        ('off', 'off'),
        ('adaptive', 'adaptive'),
        ('ADAPTIVE', 'adaptive'),
    ):
      result = runner.invoke(dummy_cmd, ['--speculative-decoding', value])
      self.assertEqual(result.exit_code, 0, value)
      self.assertIn(f'speculative_decoding: {expected}', result.output)
      self.assertNotIn('deprecated', result.output)

    # The deprecated true/false values map to on/off and warn.
    for value, expected in (('true', 'on'), ('FALSE', 'off')):
      result = runner.invoke(dummy_cmd, ['--speculative-decoding', value])
      self.assertEqual(result.exit_code, 0, value)
      self.assertIn(f'speculative_decoding: {expected}', result.output)
      self.assertIn(
          "Warning: '--speculative-decoding true/false' is deprecated",
          result.output,
      )

    # Not set mode (default is None)
    result = runner.invoke(dummy_cmd, [])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('speculative_decoding: None', result.output)

    # Invalid value
    result = runner.invoke(dummy_cmd, ['--speculative-decoding', 'invalid'])
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn(
        "Error: Invalid value for '--speculative-decoding'",
        result.output,
    )

  @parameterized.parameters(
      (None, None),
      (True, 'on'),
      (False, 'off'),
      ('true', 'on'),
      ('false', 'off'),
      ('on', 'on'),
      ('OFF', 'off'),
      ('adaptive', 'adaptive'),
  )
  def test_normalize_speculative_decoding(self, value, expected):
    self.assertEqual(common.normalize_speculative_decoding(value), expected)

  def test_normalize_speculative_decoding_invalid(self):
    with self.assertRaises(ValueError):
      common.normalize_speculative_decoding('always')

  def test_ringbuffers_local_attention_options(self):
    @click.command()
    @common.common_inference_options
    def dummy_cmd(**kwargs):
      click.echo(
          f'ringbuffers_local_attention:'
          f" {kwargs.get('ringbuffers_local_attention')}"
      )

    runner = CliRunner()

    # Flag mode (no value)
    result = runner.invoke(dummy_cmd, ['--ringbuffers-local-attention'])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('ringbuffers_local_attention: True', result.output)

    # Choice true mode
    result = runner.invoke(dummy_cmd, ['--ringbuffers-local-attention', 'true'])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('ringbuffers_local_attention: True', result.output)

    # Choice false mode
    result = runner.invoke(
        dummy_cmd, ['--ringbuffers-local-attention', 'false']
    )
    self.assertEqual(result.exit_code, 0)
    self.assertIn('ringbuffers_local_attention: False', result.output)

    # Not set mode (default is None)
    result = runner.invoke(dummy_cmd, [])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('ringbuffers_local_attention: None', result.output)

  def test_head_chunked_attention_mib_options(self):
    @click.command()
    @common.common_inference_options
    def dummy_cmd(**kwargs):
      val = kwargs.get('head_chunked_attention_mib')
      click.echo(f'head_chunked_attention_mib: {val}')

    runner = CliRunner()

    for val in ('-1', '0', '512'):
      result = runner.invoke(dummy_cmd, ['--head-chunked-attention-mib', val])
      self.assertEqual(result.exit_code, 0)
      self.assertIn(f'head_chunked_attention_mib: {val}', result.output)

    result = runner.invoke(dummy_cmd, [])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('head_chunked_attention_mib: None', result.output)

    result = runner.invoke(dummy_cmd, ['--head-chunked-attention-mib', 'abc'])
    self.assertNotEqual(result.exit_code, 0)

    help_result = runner.invoke(dummy_cmd, ['--help'])
    self.assertEqual(help_result.exit_code, 0)
    self.assertNotIn('--head-chunked-attention-mib', help_result.output)

  def test_kv_cache_type_options(self):
    @click.command()
    @common.common_inference_options
    def dummy_cmd(**kwargs):
      click.echo(f"kv_cache_type: {kwargs.get('kv_cache_type')}")

    runner = CliRunner()

    for raw, expected in (
        ('INT8', 'INT8'),
        ('int8', 'INT8'),
        ('DEFAULT', 'DEFAULT'),
        ('default', 'DEFAULT'),
    ):
      result = runner.invoke(dummy_cmd, ['--kv-cache-type', raw])
      self.assertEqual(result.exit_code, 0)
      self.assertIn(f'kv_cache_type: {expected}', result.output)

    result = runner.invoke(dummy_cmd, [])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('kv_cache_type: None', result.output)

    result = runner.invoke(dummy_cmd, ['--kv-cache-type', 'fp16'])
    self.assertNotEqual(result.exit_code, 0)

    help_result = runner.invoke(dummy_cmd, ['--help'])
    self.assertEqual(help_result.exit_code, 0)
    self.assertNotIn('--kv-cache-type', help_result.output)

  def test_gpu_decode_steps_per_sync_options(self):
    @click.command()
    @common.common_inference_options
    def dummy_cmd(**kwargs):
      val = kwargs.get('gpu_decode_steps_per_sync')
      click.echo(f'gpu_decode_steps_per_sync: {val}')

    runner = CliRunner()

    # Valid int value
    result = runner.invoke(dummy_cmd, ['--gpu-decode-steps-per-sync', '4'])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('gpu_decode_steps_per_sync: 4', result.output)

    # Not set mode (default is None)
    result = runner.invoke(dummy_cmd, [])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('gpu_decode_steps_per_sync: None', result.output)

    # Invalid value (< 1)
    result = runner.invoke(dummy_cmd, ['--gpu-decode-steps-per-sync', '0'])
    self.assertNotEqual(result.exit_code, 0)
    self.assertIn(
        "Error: Invalid value for '--gpu-decode-steps-per-sync'",
        result.output,
    )

  def test_enable_ynnpack_options(self):
    @click.command()
    @common.common_inference_options
    def dummy_cmd(**kwargs):
      click.echo(f"enable_ynnpack: {kwargs.get('enable_ynnpack')}")

    runner = CliRunner()

    # Flag mode (no value)
    result = runner.invoke(dummy_cmd, ['--enable-ynnpack'])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('enable_ynnpack: True', result.output)

    # Explicit value: true
    result = runner.invoke(dummy_cmd, ['--enable-ynnpack', 'true'])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('enable_ynnpack: True', result.output)

    # Explicit value: false
    result = runner.invoke(dummy_cmd, ['--enable-ynnpack', 'false'])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('enable_ynnpack: False', result.output)

    # Not set mode (default is None)
    result = runner.invoke(dummy_cmd, [])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('enable_ynnpack: None', result.output)

    # Test hidden from --help
    result = runner.invoke(dummy_cmd, ['--help'])
    self.assertEqual(result.exit_code, 0)
    self.assertNotIn('--enable-ynnpack', result.output)

  def test_gpu_enable_metal_residency_set_options(self):
    @click.command()
    @common.common_inference_options
    def dummy_cmd(**kwargs):
      click.echo(
          'gpu_enable_metal_residency_set:'
          f" {kwargs.get('gpu_enable_metal_residency_set')}"
      )

    runner = CliRunner()

    # Flag mode (no value)
    result = runner.invoke(dummy_cmd, ['--gpu-enable-metal-residency-set'])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('gpu_enable_metal_residency_set: True', result.output)

    # Explicit value: true
    result = runner.invoke(
        dummy_cmd, ['--gpu-enable-metal-residency-set', 'true']
    )
    self.assertEqual(result.exit_code, 0)
    self.assertIn('gpu_enable_metal_residency_set: True', result.output)

    # Explicit value: false
    result = runner.invoke(
        dummy_cmd, ['--gpu-enable-metal-residency-set', 'false']
    )
    self.assertEqual(result.exit_code, 0)
    self.assertIn('gpu_enable_metal_residency_set: False', result.output)

    # Not set mode (default is None)
    result = runner.invoke(dummy_cmd, [])
    self.assertEqual(result.exit_code, 0)
    self.assertIn('gpu_enable_metal_residency_set: None', result.output)

    # Hidden from help because the option is experimental.
    result = runner.invoke(dummy_cmd, ['--help'])
    self.assertEqual(result.exit_code, 0)
    self.assertNotIn('--gpu-enable-metal-residency-set', result.output)


class OpenUrlTest(parameterized.TestCase):

  def _start_http_server(
      self, handler: type[http.server.BaseHTTPRequestHandler]
  ) -> int:
    """Serves `handler` on a free local port until the test ends."""
    server = http.server.HTTPServer(('127.0.0.1', 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    self.addCleanup(server.server_close)
    self.addCleanup(server.shutdown)
    return server.server_port

  def test_open_url_redirects(self):
    data_requests: list[tuple[str | None, ...]] = []

    class _RedirectingHandler(http.server.BaseHTTPRequestHandler):

      def do_GET(self):  # pylint: disable=invalid-name
        if self.path == '/ftp':
          self.send_response(302)
          self.send_header('Location', 'ftp://127.0.0.1:1/model.litertlm')
          self.end_headers()
          return
        if self.path.startswith('/to/'):
          target_port = self.path.removeprefix('/to/')
          self.send_response(302)
          self.send_header('Location', f'http://127.0.0.1:{target_port}/data')
          self.end_headers()
          return
        data_requests.append((
            self.headers.get('Host'),
            self.headers.get('Authorization'),
            self.headers.get('Cookie'),
            self.headers.get('Proxy-Authorization'),
        ))
        self.send_response(200)
        self.send_header('Content-Length', '4')
        self.end_headers()
        self.wfile.write(b'data')

      def log_message(self, format, *args):  # pylint: disable=redefined-builtin
        pass

    first_port = self._start_http_server(_RedirectingHandler)
    other_port = self._start_http_server(_RedirectingHandler)
    for redirect, target_port, expected_credentials in [
        (
            'same server',
            first_port,
            ('Bearer tok', 'session=1', 'Basic cHJveHk='),
        ),
        ('other server', other_port, (None, None, None)),
    ]:
      with self.subTest(redirect=redirect):
        req = urllib.request.Request(
            f'http://127.0.0.1:{first_port}/to/{target_port}',
            headers={
                'Authorization': 'Bearer tok',
                'Cookie': 'session=1',
                'Proxy-Authorization': 'Basic cHJveHk=',
            },
        )
        with common.open_url(req) as response:
          self.assertEqual(response.read(), b'data')
        self.assertEqual(
            data_requests[-1],
            (f'127.0.0.1:{target_port}', *expected_credentials),
        )

    with self.assertRaisesRegex(urllib.error.HTTPError, 'is not allowed'):
      common.open_url(
          urllib.request.Request(f'http://127.0.0.1:{first_port}/ftp')
      )

  @parameterized.named_parameters(
      (
          'cdn_host_strips_credentials',
          'https://huggingface.co/a',
          'https://cdn-lfs.hf.co/b',
          False,
      ),
      (
          'https_to_http_downgrade_strips_credentials',
          'https://huggingface.co/a',
          'http://huggingface.co/b',
          False,
      ),
      (
          'explicit_default_port_keeps_credentials',
          'https://huggingface.co/a',
          'https://huggingface.co:443/b',
          True,
      ),
      (
          'case_insensitive_host_keeps_credentials',
          'https://huggingface.co/a',
          'https://HuggingFace.co/b',
          True,
      ),
  )
  def test_redirect_request_credential_handling(
      self,
      source_url: str,
      target_url: str,
      keeps_credentials: bool,
  ):
    req = urllib.request.Request(
        source_url,
        headers={
            'Authorization': 'Bearer tok',
            'Cookie': 'session=1',
            'Proxy-Authorization': 'Basic cHJveHk=',
            'User-Agent': 'litert-lm',
        },
    )
    # pylint: disable=protected-access
    new_req = common._RedirectHandler().redirect_request(
        req, None, 302, 'Found', {}, target_url
    )
    self.assertIsNotNone(new_req)
    assert new_req is not None
    self.assertEqual(new_req.get_header('User-agent'), 'litert-lm')
    if keeps_credentials:
      self.assertEqual(new_req.get_header('Authorization'), 'Bearer tok')
      self.assertEqual(new_req.get_header('Cookie'), 'session=1')
      self.assertEqual(
          new_req.get_header('Proxy-authorization'), 'Basic cHJveHk='
      )
    else:
      self.assertIsNone(new_req.get_header('Authorization'))
      self.assertIsNone(new_req.get_header('Cookie'))
      self.assertIsNone(new_req.get_header('Proxy-authorization'))

  @parameterized.named_parameters(
      ('non_http_scheme', 'ftp://example.com/model.litertlm'),
      ('out_of_range_port', 'https://cdn.example:99999/x'),
      ('non_numeric_port', 'https://cdn.example:abc/x'),
  )
  def test_redirect_request_rejects_disallowed_target(self, target_url: str):
    req = urllib.request.Request(
        'https://huggingface.co/a', headers={'Authorization': 'Bearer tok'}
    )
    with self.assertRaisesRegex(urllib.error.HTTPError, 'is not allowed'):
      # pylint: disable=protected-access
      common._RedirectHandler().redirect_request(
          req, None, 302, 'Found', {}, target_url
      )

  def test_redirect_request_returns_none_when_super_declines(self):
    req = urllib.request.Request(
        'https://example.com/a', headers={'Authorization': 'Bearer tok'}
    )
    with mock.patch.object(
        urllib.request.HTTPRedirectHandler,
        'redirect_request',
        return_value=None,
    ):
      # pylint: disable=protected-access
      self.assertIsNone(
          common._RedirectHandler().redirect_request(
              req, None, 302, 'Found', {}, 'https://other.example/b'
          )
      )


class StreamDownloadTest(parameterized.TestCase):

  def _response(self, body):
    response = mock.create_autospec(
        http.client.HTTPResponse, spec_set=True, instance=True
    )
    response.read.side_effect = io.BytesIO(body).read
    return response

  @parameterized.named_parameters(
      ('with_content_length', 10),
      ('without_content_length', None),
  )
  def test_stream_download_writes_body(self, length):
    download_dir = pathlib.Path(self.create_tempdir().full_path)

    path = common.stream_download(
        self._response(b'model data'),
        download_dir=download_dir,
        length=length,
        format_progress=str,
    )

    self.assertEqual(path.read_bytes(), b'model data')

  def test_stream_download_short_body_raises_and_removes_file(self):
    download_dir = pathlib.Path(self.create_tempdir().full_path)

    with self.assertRaisesRegex(
        urllib.error.URLError, 'got only 5 out of 10 bytes'
    ):
      common.stream_download(
          self._response(b'model'),
          download_dir=download_dir,
          length=10,
          format_progress=str,
      )

    self.assertEmpty(list(download_dir.iterdir()))


if __name__ == '__main__':
  absltest.main()
