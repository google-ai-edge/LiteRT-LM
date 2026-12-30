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

"""Verifies LiteRT-Omni C API headers, version tags, symbols, and ELF exports."""

import os
import re
import struct

from absl import flags
from absl.testing import absltest

from python.runfiles import runfiles

_BUILD_FILE = flags.DEFINE_string(
    "build_file",
    None,
    "Rlocationpath of omni/c/BUILD.",
)
_HEADERS = flags.DEFINE_multi_string(
    "header",
    [],
    "Rlocationpaths of public LiteRT-Omni C API headers to inspect.",
)
_SYMBOLS_FILE = flags.DEFINE_string(
    "symbols",
    None,
    "Rlocationpath of omni_c_api_symbols.txt.",
)
_SHARED_LIB = flags.DEFINE_string(
    "shared_lib",
    "",
    "Optional rlocationpath of a linked Linux shared library to inspect.",
)

_EXPORT_RE = re.compile(r"^\s*LITERT_OMNI_C_API_EXPORT\b")
_ADDED_RE = re.compile(r"\bAdded in version \d+\.\d+\.\d+\.")
_TAG_RE = re.compile(r"\b(?:Added|Changed) in version (\d+)\.(\d+)\.(\d+)\b")
_FUNCTION_NAME_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_VERSION_MACRO_RE = re.compile(
    r"^\s*#define\s+LITERT_OMNI_C_API_VERSION_(MAJOR|MINOR|PATCH)\s+(\d+)\s*$"
)
_INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+\.h)"')

# ELF64 constants.
_ELF_MAGIC = b"\x7fELF"
_ELFCLASS64 = 2
_ELFDATA2LSB = 1
_SHT_DYNSYM = 11
_SHT_GNU_VERDEF = 0x6FFFFFFD
_SHT_GNU_VERSYM = 0x6FFFFFFF
_SHN_UNDEF = 0
_STB_GLOBAL = 1
_STB_WEAK = 2

_EXPECTED_VERSION_NODE = "LITERT_OMNI_C_API_0.1"


def _read_c_string(buf: bytes, offset: int) -> str:
  end = buf.find(b"\x00", offset)
  if end == -1:
    end = len(buf)
  return buf[offset:end].decode("utf-8", errors="replace")


def _parse_elf64_exported_symbols(path: str) -> dict[str, str]:
  """Returns {symbol_name: version_node_or_empty} for defined dynsym exports."""
  with open(path, "rb") as f:
    data = f.read()

  if len(data) < 64 or data[:4] != _ELF_MAGIC:
    raise AssertionError(f"{path} is not a valid ELF file.")
  if data[4] != _ELFCLASS64 or data[5] != _ELFDATA2LSB:
    raise AssertionError(f"{path} is not a 64-bit little-endian ELF file.")

  _, _, _, _, _, _, e_shoff, _, _, _, _, e_shentsize, e_shnum, _ = (
      struct.unpack_from("<16sHHIQQQIHHHHHH", data, 0)
  )
  shdrs = []
  for idx in range(e_shnum):
    off = e_shoff + idx * e_shentsize
    shdrs.append(struct.unpack_from("<IIQQQQIIQQ", data, off))

  dynsym_shdr = None
  versym_shdr = None
  verdef_shdr = None
  for shdr in shdrs:
    sh_type = shdr[1]
    if sh_type == _SHT_DYNSYM:
      dynsym_shdr = shdr
    elif sh_type == _SHT_GNU_VERSYM:
      versym_shdr = shdr
    elif sh_type == _SHT_GNU_VERDEF:
      verdef_shdr = shdr

  if dynsym_shdr is None:
    raise AssertionError(f"{path} has no SHT_DYNSYM section.")

  strtab_shdr = shdrs[dynsym_shdr[6]]
  strtab = data[strtab_shdr[4] : strtab_shdr[4] + strtab_shdr[5]]

  verdef_names: dict[int, str] = {}
  if verdef_shdr is not None:
    vd_strtab_shdr = shdrs[verdef_shdr[6]]
    vd_strtab = data[vd_strtab_shdr[4] : vd_strtab_shdr[4] + vd_strtab_shdr[5]]
    vd_off = verdef_shdr[4]
    vd_end = vd_off + verdef_shdr[5]
    while vd_off < vd_end:
      _, _, vd_ndx, vd_cnt, _, vd_aux, vd_next = struct.unpack_from(
          "<HHHHIII", data, vd_off
      )
      if vd_cnt > 0:
        vda_name, _ = struct.unpack_from("<II", data, vd_off + vd_aux)
        verdef_names[vd_ndx] = _read_c_string(vd_strtab, vda_name)
      if vd_next == 0:
        break
      vd_off += vd_next

  sym_size = dynsym_shdr[9] or 24
  num_syms = dynsym_shdr[5] // sym_size
  versym_indices: list[int] = []
  if versym_shdr is not None:
    for i in range(num_syms):
      (ver_val,) = struct.unpack_from("<H", data, versym_shdr[4] + i * 2)
      versym_indices.append(ver_val & 0x7FFF)

  exported: dict[str, str] = {}
  for i in range(num_syms):
    st_name, st_info, _, st_shndx, _, _ = struct.unpack_from(
        "<IBBHQQ", data, dynsym_shdr[4] + i * sym_size
    )
    if st_shndx == _SHN_UNDEF:
      continue
    bind = st_info >> 4
    if bind not in (_STB_GLOBAL, _STB_WEAK):
      continue
    name = _read_c_string(strtab, st_name)
    if not name:
      continue
    version = ""
    if i < len(versym_indices):
      version = verdef_names.get(versym_indices[i], "")
    exported[name] = version
  return exported


class OmniCApiAbiTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    r = runfiles.Create()
    if r is None:
      self.fail("Failed to create runfiles object.")
    self._runfiles = r

    build_rloc = _BUILD_FILE.value
    if not build_rloc:
      self.fail("--build_file must be provided.")
    build_path = self._runfiles.Rlocation(build_rloc)
    if not build_path or not os.path.exists(build_path):
      self.fail(f"Missing BUILD file: {build_rloc}")
    with open(build_path, encoding="utf-8") as f:
      self.build_content = f.read()

    self.assertNotEmpty(_HEADERS.value, "--header must be provided.")
    symbols_rloc = _SYMBOLS_FILE.value
    if not symbols_rloc:
      self.fail("--symbols must be provided.")

    self.headers: dict[str, list[str]] = {}
    for rloc in _HEADERS.value:
      path = self._runfiles.Rlocation(rloc)
      if not path or not os.path.exists(path):
        self.fail(f"Missing header: {rloc}")
      with open(path, encoding="utf-8") as f:
        self.headers[os.path.basename(rloc)] = f.read().splitlines()

    sym_path = self._runfiles.Rlocation(symbols_rloc)
    if not sym_path or not os.path.exists(sym_path):
      self.fail(f"Missing symbols file: {symbols_rloc}")
    with open(sym_path, encoding="utf-8") as f:
      self.listed_symbols = [
          line.strip()
          for line in f
          if line.strip() and not line.lstrip().startswith("#")
      ]

  def _parse_omni_c_api_lib_hdrs(self) -> list[str]:
    match = re.search(
        r'cc_library\(\s*name\s*=\s*"omni_c_api_lib",.*?\bhdrs\s*=\s*'
        r"(?:\[(.*?)\]|([A-Za-z_]\w*))",
        self.build_content,
        re.DOTALL,
    )
    if match is None:
      self.fail("Could not find cc_library 'omni_c_api_lib' hdrs in BUILD.")
    hdrs_block = match.group(1)
    if hdrs_block is None:
      var_name = match.group(2)
      var_match = re.search(
          rf"^{re.escape(var_name)}\s*=\s*\[(.*?)\]",
          self.build_content,
          re.MULTILINE | re.DOTALL,
      )
      if var_match is None:
        self.fail(f"Could not resolve hdrs variable {var_name!r} in BUILD.")
      hdrs_block = var_match.group(1)
    hdrs = sorted(re.findall(r'"([^"]+\.h)"', hdrs_block))
    self.assertNotEmpty(hdrs)
    return hdrs

  def _parse_header_version(self) -> tuple[int, int, int]:
    parts: dict[str, int] = {}
    for lines in self.headers.values():
      for line in lines:
        match = _VERSION_MACRO_RE.match(line)
        if match:
          parts[match.group(1)] = int(match.group(2))
    self.assertEqual(
        set(parts.keys()),
        {"MAJOR", "MINOR", "PATCH"},
        "Missing LITERT_OMNI_C_API_VERSION_{MAJOR,MINOR,PATCH} macros.",
    )
    return (parts["MAJOR"], parts["MINOR"], parts["PATCH"])

  def _extract_declared_symbols(self) -> list[str]:
    declared: list[str] = []
    for name, lines in self.headers.items():
      for i, line in enumerate(lines):
        if not _EXPORT_RE.match(line):
          continue
        snippet = " ".join(lines[i : i + 4])
        match = _FUNCTION_NAME_RE.search(snippet)
        if match is None:
          self.fail(
              f"Could not parse exported function name at {name}:{i + 1}:"
              f" {snippet}"
          )
        declared.append(match.group(1))
    return declared

  def test_all_public_headers_scanned_and_included_in_umbrella_api_h(self):
    lib_hdrs = self._parse_omni_c_api_lib_hdrs()
    self.assertEqual(
        sorted(self.headers.keys()),
        lib_hdrs,
        "Test --header flags must match omni_c_api_lib hdrs in BUILD.",
    )
    self.assertIn("api.h", self.headers)
    expected_group_hdrs = sorted(h for h in lib_hdrs if h != "api.h")

    apple_includes: list[str] = []
    non_apple_includes: list[str] = []
    section = None
    for line in self.headers["api.h"]:
      stripped = line.strip()
      if stripped == "#if defined(__APPLE__)":
        section = "apple"
        continue
      if stripped == "#else":
        section = "non_apple"
        continue
      if stripped == "#endif":
        section = None
        continue
      inc_match = _INCLUDE_RE.match(line)
      if inc_match:
        basename = os.path.basename(inc_match.group(1))
        if section == "apple":
          apple_includes.append(basename)
        elif section == "non_apple":
          non_apple_includes.append(basename)

    self.assertEqual(
        sorted(apple_includes),
        expected_group_hdrs,
        "api.h __APPLE__ branch must include all group headers.",
    )
    self.assertEqual(
        sorted(non_apple_includes),
        expected_group_hdrs,
        "api.h non-__APPLE__ branch must include all group headers.",
    )

  def test_every_export_has_added_in_version_tag(self):
    num_exports = 0
    untagged: list[str] = []
    for name, lines in self.headers.items():
      for i, line in enumerate(lines):
        if not _EXPORT_RE.match(line):
          continue
        num_exports += 1
        comment: list[str] = []
        j = i - 1
        while j >= 0 and lines[j].lstrip().startswith("//"):
          comment.append(lines[j])
          j -= 1
        if not any(_ADDED_RE.search(c) for c in comment):
          snippet = " ".join(lines[i : i + 4])
          match = _FUNCTION_NAME_RE.search(snippet)
          untagged.append(
              f"{name}:{i + 1}: {match.group(1) if match else line}"
          )

    self.assertGreater(num_exports, 0, "Found no LITERT_OMNI_C_API_EXPORT.")
    self.assertEmpty(
        untagged,
        "Exported declarations missing 'Added in version X.Y.Z.':\n"
        + "\n".join(untagged),
    )

  def test_no_version_tag_is_newer_than_header_version(self):
    header_version = self._parse_header_version()
    too_new: list[str] = []
    for name, lines in self.headers.items():
      for i, line in enumerate(lines):
        for match in _TAG_RE.finditer(line):
          if tuple(int(g) for g in match.groups()) > header_version:
            too_new.append(f"{name}:{i + 1}: {line.strip()}")

    self.assertEmpty(
        too_new,
        f"Version tags newer than {header_version}:\n" + "\n".join(too_new),
    )

  def test_symbol_list_matches_headers(self):
    self.assertNotEmpty(self.listed_symbols)
    self.assertEqual(
        self.listed_symbols,
        sorted(self.listed_symbols),
        "omni_c_api_symbols.txt must be sorted with LC_ALL=C sort.",
    )
    self.assertEqual(
        len(self.listed_symbols),
        len(set(self.listed_symbols)),
        "omni_c_api_symbols.txt contains duplicate symbols.",
    )

    declared = self._extract_declared_symbols()
    bad_prefix = [s for s in declared if not s.startswith("litert_omni_")]
    self.assertEmpty(
        bad_prefix,
        "Exported C API symbols must start with 'litert_omni_':\n"
        + "\n".join(bad_prefix),
    )
    self.assertEqual(
        len(declared),
        len(set(declared)),
        "Duplicate LITERT_OMNI_C_API_EXPORT declarations found.",
    )
    self.assertEqual(sorted(declared), self.listed_symbols)

  def test_shared_lib_exported_symbols(self):
    if not _SHARED_LIB.value:
      self.skipTest("--shared_lib not provided.")

    so_path = self._runfiles.Rlocation(_SHARED_LIB.value)
    if not so_path or not os.path.exists(so_path):
      self.fail(f"Missing shared library: {_SHARED_LIB.value}")

    exported = _parse_elf64_exported_symbols(so_path)
    self.assertNotEmpty(exported)

    omni_syms = sorted(
        sym for sym in exported if sym.startswith("litert_omni_")
    )
    self.assertEqual(omni_syms, self.listed_symbols)

    wrong_version = [
        f"{sym} (version={exported[sym]!r})"
        for sym in omni_syms
        if exported[sym] != _EXPECTED_VERSION_NODE
    ]
    self.assertEmpty(
        wrong_version,
        f"Symbols missing expected ELF version {_EXPECTED_VERSION_NODE}:\n"
        + "\n".join(wrong_version),
    )

    leaked = sorted(
        sym
        for sym in exported
        if not sym.startswith("litert_omni_")
        and sym != _EXPECTED_VERSION_NODE
        and not sym.startswith("__start_")
        and not sym.startswith("__stop_")
    )
    self.assertEmpty(
        leaked,
        "Unexpected non-C-API symbols exported by shared library:\n"
        + "\n".join(leaked),
    )


if __name__ == "__main__":
  absltest.main()
