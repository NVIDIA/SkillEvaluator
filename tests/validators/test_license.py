# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for license compliance validator."""

import re
from pathlib import Path

import pytest

from skillevaluator.config import load_license_config
from skillevaluator.validators.license import LicenseDetection, LicenseValidator

GPL_V3_LICENSE_TEXT = """
                    GNU GENERAL PUBLIC LICENSE
                       Version 3, 29 June 2007

 Copyright (C) 2007 Free Software Foundation, Inc. <https://fsf.org/>
 Everyone is permitted to copy and distribute verbatim copies
 of this license document, but changing it is not allowed.
"""

APACHE_2_LICENSE_TEXT = """
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.
"""

MIT_LICENSE_TEXT = """MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
"""

# The license template has no title, so the word "BSD" is nowhere in it
UNTITLED_BSD_LICENSE_TEXT = """{notice}

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
{last_clause}
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

MIT_0_LICENSE_TEXT = """MIT No Attribution

Copyright 2026 Example

Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in the Software
without restriction, including without limitation the rights to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

# The entries without a version are words such as "Proprietary"
BLOCKED_LICENSE_NAMES = [name for name in load_license_config()["blocked_licenses"] if re.search(r"\d", name)] + [
    *("GNU Affero GPL v3", "GNU General Public v3", "MPLv2", "CC BY-NC-SA 4.0"),
    *("Creative Commons Attribution-NonCommercial 4.0", "Attribution-NoDerivatives 4.0 International"),
]
BSD_NAME_CLAUSE = """{marker} Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.
"""

ZERO_CLAUSE_BSD_LICENSE_TEXT = """Zero-Clause BSD
=============

Permission to use, copy, modify, and/or distribute this software for
any purpose with or without fee is hereby granted.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL
WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES
OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE
FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY
DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN
AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT
OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
"""

ZLIB_LICENSE_TEXT = """(C) 2026 Example

This software is provided 'as-is', without any express or implied
warranty. In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

1. The origin of this software must not be misrepresented; you must not
   claim that you wrote the original software. If you use this software
   in a product, an acknowledgment in the product documentation would be
   appreciated but is not required.
2. Altered source versions must be plainly marked as such, and must not be
   misrepresented as being the original software.
3. This notice may not be removed or altered from any source distribution.
"""

# The parts of the Creative Commons texts that identify the license
CC_4_LEGAL_CODE_TEXT = """{title} 4.0 International

  g. Licensed Rights means the rights granted to You subject to the
     terms and conditions of this Public License.

The text of the Creative Commons public licenses is dedicated to the
public domain under the CC0 Public Domain Dedication.
"""

CC_4_SUMMARY_TEXT = """Creative Commons {title} 4.0 International

You are free to:
  Share - copy and redistribute the material in any medium or format

You do not have to comply with the license for elements of the material in the
public domain.

Except where otherwise noted, content on this site is licensed under a Creative Commons Attribution 4.0 International license.
"""

CC0_LEGAL_CODE_TEXT = """Creative Commons Legal Code

CC0 1.0 Universal

    CREATIVE COMMONS CORPORATION IS NOT A LAW FIRM AND DOES NOT PROVIDE
    LEGAL SERVICES.

4. Limitations and Disclaimers.

 a. No trademark or patent rights held by Affirmer are waived, abandoned,
    surrendered, licensed or otherwise affected by this document.
"""

CC0_SUMMARY_TEXT = """CC0 1.0 Universal

The person who associated a work with this deed has dedicated the work to the
public domain.

Except where otherwise noted, content on this site is licensed under a Creative Commons Attribution 4.0 International license.
"""

# The same footer as a Markdown link, wrapped over lines
CC0_MARKDOWN_SUMMARY_TEXT = """# CC0 1.0 Universal

The person who associated a work with this deed has dedicated the work to the
public domain.

Except where otherwise [noted](https://creativecommons.org/policies#license), content on this site
is licensed under a [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/).
"""

# =============================================================================
# FIXTURES
# =============================================================================


@pytest.fixture
def skill_with_apache_license(tmp_path: Path) -> Path:
    """Create a skill directory with Apache 2.0 license."""
    skill_dir = tmp_path / "apache-skill"
    skill_dir.mkdir()

    # Create SKILL.md with license reference
    (skill_dir / "SKILL.md").write_text("""---
name: apache-skill
description: A skill with Apache 2.0 license
license: See LICENSE.txt
---

# Apache Licensed Skill
""")

    # Create Apache 2.0 LICENSE file
    (skill_dir / "LICENSE.txt").write_text("""
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.
""")

    return skill_dir


@pytest.fixture
def skill_with_mit_license(tmp_path: Path) -> Path:
    """Create a skill directory with MIT license."""
    skill_dir = tmp_path / "mit-skill"
    skill_dir.mkdir()

    # Create SKILL.md with direct license declaration
    (skill_dir / "SKILL.md").write_text("""---
name: mit-skill
description: A skill with MIT license
license: MIT
---

# MIT Licensed Skill
""")

    (skill_dir / "LICENSE").write_text(MIT_LICENSE_TEXT)

    return skill_dir


@pytest.fixture
def skill_with_gpl_license(tmp_path: Path) -> Path:
    """Create a skill directory with GPL v3 license (blocked)."""
    skill_dir = tmp_path / "gpl-skill"
    skill_dir.mkdir()

    (skill_dir / "SKILL.md").write_text("""---
name: gpl-skill
description: A skill with GPL license
---

# GPL Licensed Skill
""")

    (skill_dir / "LICENSE").write_text(GPL_V3_LICENSE_TEXT)

    return skill_dir


@pytest.fixture
def skill_with_proprietary_license(tmp_path: Path) -> Path:
    """Create a skill directory with proprietary license."""
    skill_dir = tmp_path / "proprietary-skill"
    skill_dir.mkdir()

    (skill_dir / "SKILL.md").write_text("""---
name: proprietary-skill
description: A skill with proprietary license
---

# Proprietary Skill
""")

    (skill_dir / "LICENSE").write_text("""
PROPRIETARY SOFTWARE LICENSE

All rights reserved.
This software is confidential and proprietary.
Not for distribution.
""")

    return skill_dir


@pytest.fixture
def skill_with_spdx_headers(tmp_path: Path) -> Path:
    """Create a skill directory with SPDX headers in source files."""
    skill_dir = tmp_path / "spdx-skill"
    skill_dir.mkdir()

    (skill_dir / "SKILL.md").write_text("""---
name: spdx-skill
description: A skill with SPDX headers in source files
---

# SPDX Header Skill
""")

    # Create Python file with SPDX header
    (skill_dir / "script.py").write_text("""#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2024 Example Organization

def main():
    print("Hello, World!")

if __name__ == "__main__":
    main()
""")

    # Create another file with same license
    (skill_dir / "utils.py").write_text("""# SPDX-License-Identifier: Apache-2.0
# Utility functions

def helper():
    return True
""")

    return skill_dir


@pytest.fixture
def skill_with_no_license(tmp_path: Path) -> Path:
    """Create a skill directory with no license information."""
    skill_dir = tmp_path / "no-license-skill"
    skill_dir.mkdir()

    (skill_dir / "SKILL.md").write_text("""---
name: no-license-skill
description: A skill with no license information
---

# No License Skill
""")

    return skill_dir


@pytest.fixture
def workflow_with_license(tmp_path: Path) -> Path:
    """Create a workflow directory with license in frontmatter."""
    workflow_dir = tmp_path / "licensed-workflow"
    workflow_dir.mkdir()

    (workflow_dir / "workflow-rules.mdc").write_text("""---
alwaysApply: false
title: Licensed Workflow
description: A workflow with explicit license
license: BSD-3-Clause
metadata:
  author: Test <test@example.com>
---

# Licensed Workflow

This workflow is BSD licensed.
""")

    return workflow_dir


def create_skill_with_license_file_only(tmp_path: Path, name: str) -> Path:
    """Create a skill whose LICENSE file is valid but SKILL.md has no license field."""
    skill_dir = tmp_path / name
    skill_dir.mkdir()

    (skill_dir / "SKILL.md").write_text(f"""---
name: {name}
description: Skill with a LICENSE file but no frontmatter license declaration
---

# License File Only
""")

    (skill_dir / "LICENSE").write_text("""MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction.
""")

    return skill_dir


def create_skill_with_declared_license_and_file(
    tmp_path: Path, name: str, declared_license: str, license_text: str
) -> Path:
    """Create a skill with both SKILL.md license and LICENSE file content."""
    skill_dir = tmp_path / name
    skill_dir.mkdir()

    (skill_dir / "SKILL.md").write_text(f"""---
name: {name}
description: Skill with both frontmatter and file license declarations
license: {declared_license}
---

# Declared License Skill
""")

    (skill_dir / "LICENSE").write_text(license_text)

    return skill_dir


def create_skill_with_declared_license(tmp_path: Path, name: str, declared_license: str) -> Path:
    """Create a skill whose only license signal is its SKILL.md license field."""
    skill_dir = tmp_path / name
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(f"""---
name: {name}
description: Skill with a declared license expression
license: "{declared_license}"
---

# Declared License Expression
""")
    return skill_dir


# =============================================================================
# BASIC VALIDATION TESTS
# =============================================================================


class TestLicenseValidator:
    """Test cases for LicenseValidator."""

    def test_validator_properties(self):
        """Test validator name and description."""
        validator = LicenseValidator()
        assert validator.name == "License Compliance"
        assert "license" in validator.description.lower()

    def test_config_loading(self):
        """Test that license config loads correctly."""
        validator = LicenseValidator()
        config = validator.config

        assert "allowed_licenses" in config
        assert "blocked_licenses" in config
        assert "license_patterns" in config
        assert "Apache-2.0" in config["allowed_licenses"]
        assert "GPL-3.0" in config["blocked_licenses"]

    def test_strict_mode_initialization(self):
        """Test strict mode flag."""
        validator_default = LicenseValidator()
        validator_strict = LicenseValidator(strict_mode=True)

        assert validator_default.strict_mode is False
        assert validator_strict.strict_mode is True


# =============================================================================
# TIER 1: FRONTMATTER DETECTION TESTS
# =============================================================================


class TestFrontmatterDetection:
    """Test Tier 1: Frontmatter license detection."""

    def test_detects_direct_license_in_frontmatter(self, skill_with_mit_license: Path):
        """Test detection of direct license declaration in frontmatter."""
        validator = LicenseValidator()
        result = validator.validate(skill_with_mit_license)

        assert result.passed
        assert result.metadata.get("license") == "MIT"
        assert result.metadata.get("license_status") == "allowed"
        assert all(f.check_name != "frontmatter_license_missing" for f in result.findings)
        assert any(detail.check_name == "license_compliance" for detail in result.success_details)

    def test_detects_file_reference_in_frontmatter(self, skill_with_apache_license: Path):
        """Test detection of license file reference in frontmatter."""
        validator = LicenseValidator()
        result = validator.validate(skill_with_apache_license)

        assert result.passed
        assert "Apache-2.0" in result.metadata.get("license", "")
        assert any("LICENSE" in m for m in result.messages)
        assert all(f.check_name != "frontmatter_license_mismatch" for f in result.findings)

    @pytest.mark.parametrize("license_file", [None, MIT_LICENSE_TEXT], ids=["no-file", "mit-file"])
    @pytest.mark.parametrize(
        ("declared", "blocked"),
        [
            ("GPL-3.0-only, see LICENSE.txt", "GPL-3.0-only"),
            ("GPL-3.0-only (see LICENSE.txt)", "GPL-3.0-only"),
            ("LGPL-2.1+, see LICENSE.txt", "LGPL-2.1+"),
            ("See LICENSE.txt (GPL-3.0-only)", "GPL-3.0-only"),
            ("See LICENSE.txt, GPL-3.0-only", "GPL-3.0-only"),
            ("See LICENSE.txt; GPL-3.0-only", "GPL-3.0-only"),
            ("See LICENSE.txt - GPL-3.0-only", "GPL-3.0-only"),
            ("See LICENSE.txt: Proprietary", "Proprietary"),
            ("See LICENSE.txt / AGPL-3.0-only", "AGPL-3.0-only"),
            ("See LICENSE.txt. LGPL-2.1+", "LGPL-2.1+"),
            ("Refer to ./LICENSE, GPL-3.0-only", "GPL-3.0-only"),
            ("See the docs/LICENSE file, GPL-3.0-only", "GPL-3.0-only"),
            ("Refer to COPYING — GPL-3.0-only", "GPL-3.0-only"),
            ("MIT; see LICENSE.txt, GPL-3.0-only", "GPL-3.0-only"),
            ("MIT OR AGPL-3.0; refer to COPYING", "AGPL-3.0"),
            ("Proprietary. LICENSE.txt has complete terms", "Proprietary"),
            ("GPL-3.0-only, see LICENSE, and NOTICE", "GPL-3.0-only"),
            ("Proprietary. See LICENSE: terms apply", "Proprietary"),
            ("MIT OR GPL-3.0, see LICENSE, and NOTICE", "GPL-3.0"),
            ("MIT, see LICENSE.txt", None),
            ("MIT (not GPL-3.0), see LICENSE.txt", None),
            ("MIT License. All rights reserved. See LICENSE.txt", None),
            ("MIT License, commercial and private use allowed, see LICENSE.txt", None),
            ("See LICENSE.txt, not GPL-3.0", None),
            ("Free for personal, commercial and other use. See LICENSE.txt", None),
            ("See LICENSE.txt, free for personal, commercial and other use", None),
        ],
    )
    def test_blocked_license_beside_file_reference_fails(
        self, tmp_path: Path, declared: str, blocked: str | None, license_file: str | None
    ):
        """A missing or allowed license file must not hide the blocked license named beside the reference."""
        skill_dir = create_skill_with_declared_license(tmp_path, "file-reference", declared)
        if license_file:
            (skill_dir / "LICENSE.txt").write_text(license_file)

        result = LicenseValidator().validate(skill_dir)

        findings = [(f.check_name, f.file_path, f.message) for f in result.findings]
        if blocked:
            message = f"License '{blocked}' is not allowed (restrictive/copyleft)"
            assert findings == [("blocked_license", "SKILL.md", message)]
        else:
            assert result.passed and not findings
            assert result.metadata.get("license") == ("MIT" if license_file else None)

    def test_direct_frontmatter_license_matches_license_file(self, skill_with_mit_license: Path):
        """Matching SKILL.md and LICENSE declarations should pass."""
        result = LicenseValidator().validate(skill_with_mit_license)

        assert result.passed
        assert result.metadata.get("license_status") == "allowed"
        assert all(f.check_name != "frontmatter_license_mismatch" for f in result.findings)

    def test_mit_frontmatter_does_not_hide_gpl_license_file(self, tmp_path: Path):
        """MIT in frontmatter must not hide a GPL LICENSE file (#85)."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "mit-claims-gpl-body",
            "MIT",
            GPL_V3_LICENSE_TEXT,
        )

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        error_text = " ".join(result.errors).lower()
        assert any(token in error_text for token in ("gpl", "copyleft", "blocked", "conflict", "mismatch"))
        assert not any("License: MIT (ALLOWED" in message for message in result.messages)
        assert result.metadata.get("license_status") != "allowed"

    def test_mit_frontmatter_without_license_file_is_allowed(self, tmp_path: Path):
        """Frontmatter-only MIT remains allowed when no LICENSE file exists."""
        skill_dir = tmp_path / "mit-frontmatter-only"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: mit-frontmatter-only
description: MIT in frontmatter with no LICENSE file
license: MIT
---

# MIT Frontmatter Only
""")

        result = LicenseValidator().validate(skill_dir)

        assert result.passed
        assert result.metadata.get("license") == "MIT"
        assert result.metadata.get("license_status") == "allowed"

    @pytest.mark.parametrize(
        "empty_value",
        ["", "~", '""', '"  "', "[]", "{}"],
        ids=["blank", "null", "empty-string", "whitespace", "empty-list", "empty-mapping"],
    )
    @pytest.mark.parametrize(
        ("filename", "text", "license_id", "passed"),
        [
            ("LICENSE", MIT_LICENSE_TEXT, "MIT", True),
            ("run.py", "# SPDX-License-Identifier: GPL-3.0-only\n", "GPL-3.0-only", False),
        ],
        ids=["license-file", "blocked-spdx-header"],
    )
    def test_empty_frontmatter_license_does_not_hide_other_evidence(
        self, tmp_path: Path, empty_value: str, filename: str, text: str, license_id: str, passed: bool
    ):
        """An empty ``license:`` field declares nothing, as if the field were left out."""
        skill_dir = tmp_path / "empty-license-field"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            f"---\nname: empty-license-field\ndescription: Empty license field\nlicense: {empty_value}\n---\n"
        )
        (skill_dir / filename).write_text(text)

        result = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert result.passed is passed
        assert result.metadata.get("license") == license_id
        assert result.metadata.get("license_status") == ("allowed" if passed else "blocked")

    def test_gpl_license_file_without_frontmatter_is_blocked(self, skill_with_gpl_license: Path):
        """LICENSE-only GPL remains blocked when frontmatter has no license field."""
        result = LicenseValidator().validate(skill_with_gpl_license)

        assert not result.passed
        assert any(f.check_name == "blocked_license" for f in result.findings)
        error_text = " ".join(result.errors).lower()
        assert "gpl" in error_text or "copyleft" in error_text

    def test_gpl_frontmatter_is_not_hidden_by_mit_license_file(self, tmp_path: Path):
        """Blocked frontmatter must still fail even if the LICENSE file is allowed."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "gpl-claims-mit-body",
            "GPL-3.0",
            MIT_LICENSE_TEXT,
        )

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert any(f.check_name == "blocked_license" for f in result.findings)
        assert result.metadata.get("license_status") != "allowed"

    @pytest.mark.parametrize(
        ("license_id", "license_text"),
        [("Apache-2.0", APACHE_2_LICENSE_TEXT), ("MIT-0", MIT_0_LICENSE_TEXT)],
        ids=["Apache-2.0", "MIT-0"],
    )
    def test_conflicting_allowed_licenses_fail_closed(self, tmp_path: Path, license_id: str, license_text: str):
        """MIT frontmatter vs another allowed LICENSE must not silently pick either side."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "mit-vs-other-body",
            "MIT",
            license_text,
        )

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        error_text = " ".join(result.errors).lower()
        assert any(token in error_text for token in ("conflict", "mismatch", "differ"))
        assert any(f.check_name == "frontmatter_license_mismatch" for f in result.findings)
        assert result.metadata["license"] == f"MIT vs {license_id}"
        assert result.metadata.get("license_status") == "conflict"
        assert not any("ALLOWED - permissive" in message for message in result.messages)

    def test_copying_gpl_is_not_hidden_by_mit_license_file(self, tmp_path: Path):
        """MIT LICENSE plus GPL COPYING must fail closed even with MIT frontmatter."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "mit-license-gpl-copying",
            "MIT",
            MIT_LICENSE_TEXT,
        )
        (skill_dir / "COPYING").write_text(GPL_V3_LICENSE_TEXT)

        result = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert not result.passed
        assert any(f.check_name == "blocked_license" for f in result.findings)
        assert result.metadata.get("license_status") == "blocked"
        assert not any("License: MIT (ALLOWED" in message for message in result.messages)

    def test_single_file_mit_and_gpl_signatures_fail_closed(self, tmp_path: Path):
        """One LICENSE file matching both MIT and GPL patterns must not report MIT allowed."""
        skill_dir = tmp_path / "dual-signature-license"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: dual-signature-license
description: LICENSE file contains both MIT and GPL signatures
license: MIT
---

# Dual signature
""")
        (skill_dir / "LICENSE").write_text(MIT_LICENSE_TEXT + "\n" + GPL_V3_LICENSE_TEXT)

        result = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert not result.passed
        assert any(f.check_name == "blocked_license" for f in result.findings)
        assert result.metadata.get("license_status") == "blocked"

    def test_unrecognized_lgpl21_license_file_fails_closed(self, tmp_path: Path):
        """A present LICENSE file without a configured signature cannot be treated as absent."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "mit-frontmatter-lgpl21-file",
            "MIT",
            """GNU LESSER GENERAL PUBLIC LICENSE
Version 2.1, February 1999

Copyright (C) 1991, 1999 Free Software Foundation, Inc.
""",
        )

        result = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert not result.passed
        assert any(f.check_name == "unrecognized_license_file" for f in result.findings)
        assert result.metadata.get("license_status") == "unrecognized"
        assert result.metadata.get("license_status") != "allowed"

    def test_notice_apache_attribution_does_not_conflict_with_mit(self, tmp_path: Path):
        """NOTICE stays informational; Apache text there must not mismatch MIT LICENSE."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "mit-with-apache-notice",
            "MIT",
            MIT_LICENSE_TEXT,
        )
        (skill_dir / "NOTICE").write_text(APACHE_2_LICENSE_TEXT)

        result = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert result.passed
        assert all(f.check_name != "frontmatter_license_mismatch" for f in result.findings)
        assert result.metadata.get("license_status") == "allowed"

    def test_strict_dual_license_expression_with_unknown_component_fails(self, tmp_path: Path):
        """Strict mode should fail when any expression component is unknown."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "dual-license-unknown",
            "MIT OR FOO-1.0",
            """MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction.
""",
        )

        result = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "unknown"
        assert any(f.check_name == "unknown_license" for f in result.findings)
        assert all(f.check_name != "frontmatter_license_mismatch" for f in result.findings)

    @pytest.mark.parametrize(
        "declared_license",
        [
            "CC-BY-4.0 AND Apache-2.0",
            "CC-BY-4.0 OR Apache-2.0",
            "(MIT OR Apache-2.0)",
            "(MIT OR Apache-2.0) AND BSD-3-Clause",
            "MIT OR CC-BY-4.0 AND Apache-2.0",
            "(MIT)",
            "Apache-2.0 WITH LLVM-exception",
        ],
    )
    def test_valid_spdx_expression_of_allowed_licenses_passes(self, tmp_path: Path, declared_license: str):
        """Parentheses, mixed operators and listed WITH exceptions keep an allowed expression allowed."""
        skill_dir = create_skill_with_declared_license(tmp_path, "spdx-allowed", declared_license)

        result = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert result.passed
        assert result.metadata.get("license") == declared_license
        assert result.metadata.get("license_status") == "allowed"

    @pytest.mark.parametrize(
        "declared_license",
        [
            "GPL-2.0",
            "LGPL-2.1",
            "GPL-3.0+",
            "GPL-2.0+",
            "AGPL-3.0+",
            "LGPL-2.1+",
            "LGPL-2.1-only",
            "LGPL-3.0-or-later",
            "MPL-2.0+",
            "MIT OR GPL-3.0+",
            "GPL-2.0-only WITH Classpath-exception-2.0",
            "GPL-2.0-with-classpath-exception",
            "GPL-2.0-with-GCC-exception",
            "GPL-3.0-with-autoconf-exception",
        ],
    )
    def test_version_forms_of_blocked_licenses_are_blocked(self, tmp_path: Path, declared_license: str):
        """`+`, `-only`, `-or-later` and deprecated `-with-*-exception` forms must not pass as unknown."""
        skill_dir = create_skill_with_declared_license(tmp_path, "spdx-blocked", declared_license)

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "blocked"
        assert any(f.check_name == "blocked_license" for f in result.findings)

    @pytest.mark.parametrize(
        ("declared_license", "blocked", "syntax_error"),
        [
            ("GPL-3.0 (or later)", "GPL-3.0", None),
            ("LGPL-2.1 (or any later version)", "LGPL-2.1", None),
            ("(gpl-3.0 or mit", "gpl-3.0", None),
            ("mit or (gpl-3.0", "gpl-3.0", None),
            ("mit or gpl-3.0)", "gpl-3.0", None),
            ("MIT AND (GPL-3.0", "GPL-3.0", "unbalanced parenthesis"),
            ("(GPL-3.0 OR MIT", "GPL-3.0", "unbalanced parenthesis"),
        ],
    )
    def test_blocked_license_in_malformed_value_is_blocked(
        self, tmp_path: Path, declared_license: str, blocked: str, syntax_error: str | None
    ):
        """A blocked license fails a value that does not parse, instead of being reviewed or unsupported."""
        skill_dir = create_skill_with_declared_license(tmp_path, "malformed-blocked", declared_license)

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "blocked"
        finding = next(f for f in result.findings if f.check_name == "blocked_license")
        assert finding.message == f"License '{blocked}' is not allowed (restrictive/copyleft)"
        assert not result.warnings
        syntax_messages = [message for message in result.messages if "is not valid SPDX syntax" in message]
        if syntax_error:
            assert syntax_messages == [
                f"License expression '{declared_license}' is not valid SPDX syntax: {syntax_error}"
            ]
        else:
            assert not syntax_messages

    def test_or_later_frontmatter_is_not_hidden_by_apache_license_file(self, tmp_path: Path):
        """GPL-3.0+ next to an allowed LICENSE file is blocked, not reviewed as unknown."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "gpl-or-later-with-apache-file",
            "GPL-3.0+",
            APACHE_2_LICENSE_TEXT,
        )

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "blocked"
        assert any(f.check_name == "blocked_license" for f in result.findings)

    def test_unlisted_with_exception_needs_review(self, tmp_path: Path):
        """An exception that is not in the allowlist does not inherit Apache-2.0's allowed status."""
        skill_dir = create_skill_with_declared_license(
            tmp_path,
            "spdx-unlisted-exception",
            "Apache-2.0 WITH Commons-Clause",
        )

        lenient = LicenseValidator().validate(skill_dir)
        strict = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert lenient.metadata.get("license_status") == "unknown"
        assert any("'Apache-2.0 WITH Commons-Clause' not in allowlist" in warning for warning in lenient.warnings)
        assert not strict.passed
        assert any(f.check_name == "unknown_license" for f in strict.findings)

    @pytest.mark.parametrize(
        ("declared_license", "reason"),
        [
            ("(MIT OR Apache-2.0", "unbalanced parenthesis"),
            ("MIT OR Apache-2.0)", "unbalanced parenthesis"),
            ("MIT AND", "missing license identifier after 'AND'"),
            ("OR MIT", "missing license identifier before 'OR'"),
            ("MIT OR OR Apache-2.0", "missing license identifier before 'OR'"),
            ("(MIT OR Apache-2.0) BSD-3-Clause", "missing operator before 'BSD-3-Clause'"),
            ("MIT WITH", "missing exception identifier after 'WITH'"),
            ("(MIT OR Apache-2.0) WITH LLVM-exception", "WITH must follow a single license identifier"),
        ],
    )
    def test_malformed_spdx_expression_is_rejected(self, tmp_path: Path, declared_license: str, reason: str):
        """Malformed expressions fail instead of being allowed or sent to manual review."""
        skill_dir = create_skill_with_declared_license(tmp_path, "spdx-malformed", declared_license)

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "unsupported"
        finding = next(f for f in result.findings if f.check_name == "unsupported_license_expression")
        assert finding.message == f"License expression '{declared_license}' is not valid SPDX syntax: {reason}"

    @pytest.mark.parametrize(
        ("declared_license", "status"),
        [
            ("MIT License", "allowed"),
            ("The MIT License", "allowed"),
            ("MIT XOR Apache-2.0", "unknown"),
            ("LicenseRef-Example-with-attribution", "unknown"),
            ("MIT License (MIT)", "unknown"),
            ("Apache 2.0 (with exceptions)", "unknown"),
            ("(MIT", "unknown"),
            ("mit or (apache-2.0", "unknown"),
        ],
    )
    def test_license_names_without_operators_are_not_syntax_errors(
        self, tmp_path: Path, declared_license: str, status: str
    ):
        """Values without an upper-case SPDX operator stay free-text names for name matching or review."""
        skill_dir = create_skill_with_declared_license(tmp_path, "free-text-license", declared_license)

        result = LicenseValidator().validate(skill_dir)

        assert result.passed
        assert result.metadata.get("license_status") == status
        assert all(f.check_name != "unsupported_license_expression" for f in result.findings)

    def test_expression_including_license_file_id_is_consistent(self, tmp_path: Path):
        """A LICENSE file naming one license of the declared expression is not a conflict."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "dual-license-apache-file",
            "MIT OR Apache-2.0",
            APACHE_2_LICENSE_TEXT,
        )

        result = LicenseValidator(strict_mode=True).validate(skill_dir)

        assert result.passed
        assert result.metadata.get("license_status") == "allowed"
        assert all(f.check_name != "frontmatter_license_mismatch" for f in result.findings)

    def test_expression_excluding_license_file_id_fails_closed(self, tmp_path: Path):
        """An allowed expression that omits the allowed LICENSE file's id conflicts, as a single id does."""
        skill_dir = create_skill_with_declared_license_and_file(
            tmp_path,
            "mit-and-cc-vs-apache-body",
            "MIT AND CC-BY-4.0",
            APACHE_2_LICENSE_TEXT,
        )

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "conflict"
        assert any(f.check_name == "frontmatter_license_mismatch" for f in result.findings)

    def test_workflow_frontmatter_detection(self, workflow_with_license: Path):
        """Test detection of license in workflow frontmatter."""
        validator = LicenseValidator()
        result = validator.validate(workflow_with_license)

        assert result.passed
        assert "BSD" in result.metadata.get("license", "")


# =============================================================================
# TIER 2: LICENSE FILE DETECTION TESTS
# =============================================================================


class TestLicenseFileDetection:
    """Test Tier 2: LICENSE file detection."""

    def test_detects_apache_license_file(self, skill_with_apache_license: Path):
        """Test detection of Apache 2.0 from LICENSE file."""
        validator = LicenseValidator()
        result = validator.validate(skill_with_apache_license)

        assert result.passed
        assert "Apache-2.0" in result.metadata.get("license", "")

    @pytest.mark.parametrize("license_name", ["LICENSE", "COPYING"])
    @pytest.mark.parametrize("strict_mode", [False, True])
    def test_license_symlink_outside_skill_is_not_read(self, tmp_path: Path, license_name: str, strict_mode: bool):
        """A license file that is a symlink out of the skill must not supply the skill's license."""
        host_file = tmp_path / "host_license.txt"
        host_file.write_text(APACHE_2_LICENSE_TEXT, encoding="utf-8")
        skill_dir = tmp_path / "no-declared-license"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text(
            "---\nname: no-declared-license\ndescription: Skill with no license declaration\n---\n\n# Demo\n",
            encoding="utf-8",
        )
        try:
            (skill_dir / license_name).symlink_to(host_file)
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        result = LicenseValidator(strict_mode=strict_mode).validate(skill_dir)

        assert result.metadata.get("license") is None
        assert result.metadata.get("license_status") != "allowed"
        assert result.metadata.get("license_source") != "license_file"
        problems = result.errors if strict_mode else result.warnings
        assert any("No license information found" in message for message in problems)
        assert result.passed is not strict_mode

    def test_license_symlink_inside_skill_is_still_read(self, tmp_path: Path):
        skill_dir = tmp_path / "inside-license-link"
        (skill_dir / "legal").mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: inside-license-link\ndescription: Skill with a linked license file\n---\n\n# Demo\n",
            encoding="utf-8",
        )
        (skill_dir / "legal" / "apache.txt").write_text(APACHE_2_LICENSE_TEXT, encoding="utf-8")
        try:
            (skill_dir / "LICENSE").symlink_to(skill_dir / "legal" / "apache.txt")
        except OSError as exc:
            pytest.skip(f"symlinks unavailable: {exc}")

        result = LicenseValidator().validate(skill_dir)

        assert result.passed
        assert result.metadata.get("license") == "Apache-2.0"
        assert result.metadata.get("license_source") == "license_file"

    def test_detects_mit_license_file(self, tmp_path: Path):
        """Test detection of MIT from LICENSE file only."""
        skill_dir = tmp_path / "mit-only"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: mit-only
description: Skill with MIT LICENSE file but no frontmatter declaration
---

# MIT Only
""")

        (skill_dir / "LICENSE").write_text("""MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction.
""")

        validator = LicenseValidator()
        result = validator.validate(skill_dir)

        assert result.passed
        assert "MIT" in result.metadata.get("license", "")

    def test_detects_bsd_license_file(self, tmp_path: Path):
        """Test detection of BSD-3-Clause from LICENSE file."""
        skill_dir = tmp_path / "bsd-skill"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: bsd-skill
description: BSD licensed skill
---

# BSD Skill
""")

        (skill_dir / "LICENSE.txt").write_text("""BSD 3-Clause License

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

Neither the name of the copyright holder nor the names of its
contributors may be used to endorse or promote products derived from
this software without specific prior written permission.
""")

        validator = LicenseValidator()
        result = validator.validate(skill_dir)

        assert result.passed
        assert "BSD-3-Clause" in result.metadata.get("license", "")

    @pytest.mark.parametrize(
        "notice",
        ["Copyright 2026 Example", "© 2018 Example\n(c) 2026 Example. All rights reserved.\n\nAll rights reserved."],
    )
    @pytest.mark.parametrize(
        ("last_clause", "license_id"),
        [
            ("", "BSD-2-Clause"),
            (BSD_NAME_CLAUSE.format(marker="3."), "BSD-3-Clause"),
            (BSD_NAME_CLAUSE.format(marker="*"), "BSD-3-Clause"),
        ],
        ids=["2-clause", "3-clause", "3-clause-bullet"],
    )
    def test_detects_bsd_license_file_without_title(
        self, tmp_path: Path, notice: str, last_clause: str, license_id: str
    ):
        """The BSD terms identify the license when the file never says BSD."""
        (tmp_path / "SKILL.md").write_text("---\nname: bsd-skill\ndescription: A skill\n---\n")
        (tmp_path / "LICENSE").write_text(
            UNTITLED_BSD_LICENSE_TEXT.format(notice=notice, last_clause=last_clause), encoding="utf-8"
        )

        result = LicenseValidator().validate(tmp_path)

        assert result.passed
        assert result.metadata["license"] == license_id
        assert result.metadata["license_status"] == "allowed"

    @pytest.mark.parametrize(
        ("old", "new"),
        [
            ("binary forms, with", "binary forms for non-commercial purposes, with"),
            ("permitted provided", "permitted for non-commercial purposes provided"),
            ("1. Redistributions", "0. Military use is prohibited.\n1. Redistributions"),
            ("2. Redistributions", "Military use is prohibited.\n2. Redistributions"),
            ("3. Neither", "3. All advertising materials must credit us.\n4. Neither"),
            ("THIS SOFTWARE", "4. Military use is prohibited.\nTHIS SOFTWARE"),
            (BSD_NAME_CLAUSE.format(marker="3."), "3. All advertising materials must credit us.\n"),
            ("may be used to", "may be used for commercial purposes. It may not be sold. Names may be used to"),
            ("All rights reserved.", "All rights reserved. This software is proprietary and confidential."),
            ("All rights reserved.", "Copyright 2026 Example. All rights reserved. Do not copy."),
            ("All rights reserved.", "All rights reserved.\n\n(c) Military use is prohibited."),
            ("All rights reserved.", "© 2026 Example. SPDX-License-Identifier: GPL-3.0-only\nAll rights reserved."),
            ("ARE\nDISCLAIMED.", "ARE\nDISCLAIMED. MILITARY USE IS PROHIBITED."),
            ("SUCH DAMAGE.", "SUCH DAMAGE.\n\nMilitary use is prohibited."),
            *(
                ("All rights reserved.", f"Copyright (c) 2026 Example. {name}\nAll rights reserved.")
                for name in BLOCKED_LICENSE_NAMES
            ),
        ],
    )
    def test_untitled_license_file_with_other_terms_is_not_bsd(self, tmp_path: Path, old: str, new: str):
        """BSD wording with another condition stays blocked."""
        text = UNTITLED_BSD_LICENSE_TEXT.format(
            notice="All rights reserved.", last_clause=BSD_NAME_CLAUSE.format(marker="3.")
        )
        assert old in text
        (tmp_path / "SKILL.md").write_text("---\nname: bsd-skill\ndescription: A skill\n---\n")
        (tmp_path / "LICENSE").write_text(text.replace(old, new), encoding="utf-8")

        result = LicenseValidator().validate(tmp_path)

        assert not result.passed
        assert result.metadata["license"] == "Proprietary"

    @pytest.mark.parametrize(
        ("other_text", "license_id"),
        [(MIT_LICENSE_TEXT, "MIT"), ("Icons in assets/ are CC0, public domain.\n\n", "CC0-1.0")],
        ids=["mit", "cc0-mention"],
    )
    def test_untitled_bsd_text_beside_another_license_keeps_that_license(
        self, tmp_path: Path, other_text: str, license_id: str
    ):
        """A file that adds a BSD notice to another license keeps that license."""
        (tmp_path / "SKILL.md").write_text("---\nname: bsd-skill\ndescription: A skill\n---\n")
        bsd_text = UNTITLED_BSD_LICENSE_TEXT.format(
            notice="Copyright (c) 2026 Example. All rights reserved.", last_clause=BSD_NAME_CLAUSE.format(marker="3.")
        )
        (tmp_path / "LICENSE").write_text(other_text + bsd_text, encoding="utf-8")

        result = LicenseValidator().validate(tmp_path)

        assert result.passed
        assert result.metadata["license"] == license_id

    @pytest.mark.parametrize("text", [CC_4_LEGAL_CODE_TEXT, CC_4_SUMMARY_TEXT], ids=["legal-code", "summary"])
    @pytest.mark.parametrize(
        ("title", "license_id", "status"),
        [
            ("Attribution", "CC-BY-4.0", "allowed"),
            ("Attribution-ShareAlike", "CC-BY-SA-4.0", "unknown"),
            ("Attribution-NonCommercial", "CC-BY-NC-4.0", "blocked"),
            ("Attribution-NonCommercial-ShareAlike", "CC-BY-NC-SA-4.0", "blocked"),
            ("Attribution-NoDerivatives", "CC-BY-ND-4.0", "blocked"),
            ("Attribution-NonCommercial-NoDerivatives", "CC-BY-NC-ND-4.0", "blocked"),
        ],
    )
    def test_detects_creative_commons_4_license_file(
        self, tmp_path: Path, text: str, title: str, license_id: str, status: str
    ):
        """A Creative Commons license is not read as CC0 for mentioning the public domain."""
        (tmp_path / "SKILL.md").write_text("---\nname: cc-skill\ndescription: A skill\n---\n")
        (tmp_path / "LICENSE.txt").write_text(text.format(title=title))

        result = LicenseValidator().validate(tmp_path)

        assert result.metadata["license"] == license_id
        assert result.metadata["license_status"] == status
        assert result.passed is (status != "blocked")

    @pytest.mark.parametrize(
        ("declared", "text"),
        [
            ("CC0-1.0", CC0_LEGAL_CODE_TEXT),
            ("CC0-1.0", CC0_SUMMARY_TEXT),
            ("CC0-1.0", CC0_MARKDOWN_SUMMARY_TEXT),
            ("CC0-1.0", CC0_MARKDOWN_SUMMARY_TEXT.replace("Creative Commons", "**Creative Commons**")),
            (
                "CC0-1.0",
                CC0_MARKDOWN_SUMMARY_TEXT.replace("[Creative", "[_Creative").replace("International", "International_"),
            ),
            ("CC0-1.0", "These icons are dedicated to the public domain under CC0 1.0 Universal.\n"),
            (
                "Apache-2.0 AND CC-BY-4.0",
                APACHE_2_LICENSE_TEXT + CC_4_LEGAL_CODE_TEXT.format(title="Attribution"),
            ),
            (
                "Apache-2.0",
                APACHE_2_LICENSE_TEXT + "Images: Creative Commons Attribution 4.0 International License.\n",
            ),
            ("MIT", MIT_LICENSE_TEXT + "Icons: CC0 1.0 Universal.\n"),
            ("MIT", MIT_LICENSE_TEXT + "Icons: CC0 1.0 Universal (public domain).\n"),
            (
                "MIT",
                MIT_LICENSE_TEXT
                + "Docs: Creative Commons Attribution-NonCommercial 4.0 International. You are free to open issues.\n",
            ),
            (
                "CC-BY-4.0",
                "Licensed under Creative Commons Attribution 4.0 International.\nYou are free to share and adapt it.\n",
            ),
        ],
        ids=[
            "cc0-legal-code",
            "cc0-summary",
            "cc0-markdown-summary",
            "cc0-markdown-bold-footer",
            "cc0-markdown-italic-footer",
            "cc0-notice",
            "dual-license",
            "cc-by-mention",
            "cc0-mention",
            "cc0-public-domain-mention",
            "cc-by-nc-mention",
            "cc-by-sentence",
        ],
    )
    def test_license_file_with_creative_commons_text_matches_frontmatter(
        self, tmp_path: Path, declared: str, text: str
    ):
        """The license file agrees with the license the skill declares."""
        (tmp_path / "SKILL.md").write_text(f"---\nname: cc-skill\ndescription: A skill\nlicense: {declared}\n---\n")
        (tmp_path / "LICENSE").write_text(text)

        result = LicenseValidator().validate(tmp_path)

        assert result.passed
        assert result.metadata["license"] == declared
        assert result.metadata["license_status"] == "allowed"

    @pytest.mark.parametrize("cc0_text", [CC0_LEGAL_CODE_TEXT, CC0_SUMMARY_TEXT], ids=["legal-code", "summary"])
    def test_cc0_text_beside_another_license_is_not_a_mention(self, tmp_path: Path, cc0_text: str):
        """A file with both texts still conflicts with a skill that declares only one of them."""
        (tmp_path / "SKILL.md").write_text("---\nname: cc-skill\ndescription: A skill\nlicense: MIT\n---\n")
        (tmp_path / "LICENSE").write_text(MIT_LICENSE_TEXT + cc0_text)

        result = LicenseValidator().validate(tmp_path)

        assert not result.passed
        assert result.metadata["license"] == "MIT vs CC0-1.0"
        assert result.metadata["license_status"] == "conflict"

    @pytest.mark.parametrize("declared", [True, False], ids=["frontmatter", "file-only"])
    @pytest.mark.parametrize(
        ("license_id", "license_text"),
        [
            ("MIT-0", MIT_0_LICENSE_TEXT),
            ("0BSD", ZERO_CLAUSE_BSD_LICENSE_TEXT),
            ("Zlib", ZLIB_LICENSE_TEXT),
            ("CC0-1.0", "Copyright 2026 Example. CC0 1.0, public domain.\n\n" + ZERO_CLAUSE_BSD_LICENSE_TEXT),
        ],
        ids=["MIT-0", "0BSD", "Zlib", "0BSD-below-CC0-line"],
    )
    def test_detects_short_permissive_license_file(
        self, tmp_path: Path, license_id: str, license_text: str, declared: bool
    ):
        """The text of an allowed license passes, with or without the id in SKILL.md."""
        license_field = f"license: {license_id}\n" if declared else ""
        (tmp_path / "SKILL.md").write_text(f"---\nname: test\ndescription: A skill\n{license_field}---\n")
        (tmp_path / "LICENSE").write_text(license_text)

        result = LicenseValidator().validate(tmp_path)

        assert result.passed, [finding.message for finding in result.findings]
        assert result.metadata["license"] == license_id

    @pytest.mark.parametrize(
        "license_text",
        [
            ZERO_CLAUSE_BSD_LICENSE_TEXT.replace("granted.", "granted for non-commercial use."),
            ZLIB_LICENSE_TEXT + "4. Commercial use needs a paid license.\n",
            "Commercial use needs a paid license.\n\n" + ZLIB_LICENSE_TEXT,
            "(c) Commercial use needs a paid license.\n\n" + ZLIB_LICENSE_TEXT,
            "Acme Commercial License\n\nAll rights reserved.\n\nThird-party notices\n\n" + ZLIB_LICENSE_TEXT,
            "Copyright (C) 2026 Example. Licensed under the GNU General Public License, Version 3.\n\n"
            + ZERO_CLAUSE_BSD_LICENSE_TEXT,
            "Copyright 2026 Example. SPDX-License-Identifier: GPL-3.0-only\n\n" + ZERO_CLAUSE_BSD_LICENSE_TEXT,
            "Copyright 2026 Example. Attribution-NonCommercial 4.0 International: you are free to share it.\n\n"
            + ZERO_CLAUSE_BSD_LICENSE_TEXT,
            *(f"Copyright 2026 Example. {name}\n\n{ZERO_CLAUSE_BSD_LICENSE_TEXT}" for name in BLOCKED_LICENSE_NAMES),
        ],
        ids=[
            "inside",
            "after",
            "before",
            "clause-before",
            "proprietary-with-notice",
            "gpl-line",
            "spdx-line",
            "cc-by-nc-line",
            *BLOCKED_LICENSE_NAMES,
        ],
    )
    def test_short_permissive_text_with_other_terms_fails(self, tmp_path: Path, license_text: str):
        """Terms added to a standard text, or a notice inside other terms, do not pass."""
        (tmp_path / "SKILL.md").write_text("---\nname: test\ndescription: A skill\n---\n")
        (tmp_path / "LICENSE").write_text(license_text)

        result = LicenseValidator().validate(tmp_path)

        assert not result.passed

    @pytest.mark.parametrize(
        "notice",
        [MIT_0_LICENSE_TEXT, ZERO_CLAUSE_BSD_LICENSE_TEXT, ZLIB_LICENSE_TEXT],
        ids=["MIT-0", "0BSD", "Zlib"],
    )
    def test_bundled_short_permissive_notice_does_not_conflict(self, tmp_path: Path, notice: str):
        """The notice of bundled code does not compete with the license of the skill."""
        (tmp_path / "SKILL.md").write_text("---\nname: test\ndescription: A skill\nlicense: MIT\n---\n")
        (tmp_path / "LICENSE").write_text(f"{MIT_LICENSE_TEXT}\nBundled code:\n\n{notice}")

        result = LicenseValidator().validate(tmp_path)

        assert result.passed, [finding.message for finding in result.findings]
        assert result.metadata["license"] == "MIT"


# =============================================================================
# TIER 3: SPDX HEADER DETECTION TESTS
# =============================================================================


class TestSPDXHeaderDetection:
    """Test Tier 3: SPDX header detection in source files."""

    def test_detects_spdx_header_in_python(self, skill_with_spdx_headers: Path):
        """Test detection of SPDX headers in Python files."""
        validator = LicenseValidator()
        result = validator.validate(skill_with_spdx_headers)

        assert result.passed
        assert "Apache-2.0" in result.metadata.get("license", "")
        assert any("SPDX" in m for m in result.messages)

    def test_multiple_files_same_license(self, tmp_path: Path):
        """Test detection when multiple files have same SPDX header."""
        skill_dir = tmp_path / "multi-spdx"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: multi-spdx
description: Multiple files with SPDX
---

# Multi SPDX
""")

        for i in range(3):
            (skill_dir / f"file{i}.py").write_text(f"""# SPDX-License-Identifier: MIT
# File {i}
""")

        validator = LicenseValidator()
        result = validator.validate(skill_dir)

        assert result.passed
        assert "MIT" in result.metadata.get("license", "")

    @pytest.mark.parametrize("reverse", [False, True])
    def test_blocked_header_fails_beside_more_common_allowed_headers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reverse: bool
    ):
        """Two Apache-2.0 files must not hide a GPL one, and the file named is the first by path."""
        skill_dir = tmp_path / "mixed-spdx"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("---\nname: mixed-spdx\ndescription: Mixed SPDX headers\n---\n\n# Mixed\n")
        for name, license_id in zip("abcd", ("Apache-2.0", "Apache-2.0", "GPL-3.0-only", "LGPL-2.1-only"), strict=True):
            (skill_dir / f"{name}.py").write_text(f"# SPDX-License-Identifier: {license_id}\n")
        listing = sorted(skill_dir.iterdir(), reverse=reverse)
        monkeypatch.setattr("skillevaluator.validators.license.iter_scannable_files", lambda *_args: listing)

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert [(f.check_name, f.file_path) for f in result.findings] == [("blocked_license", "c.py")]

    def test_spdx_or_expression_with_gpl_is_blocked(self, tmp_path: Path):
        """MIT OR GPL-3.0 in an SPDX header must not be truncated to allowed MIT (#86)."""
        skill_dir = tmp_path / "spdx-or-gpl"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: spdx-or-gpl
description: Skill whose only license signal is an SPDX OR expression
---

# SPDX OR
""")
        (skill_dir / "script.py").write_text("""# SPDX-License-Identifier: MIT OR GPL-3.0
print("hi")
""")

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "blocked"
        assert "GPL-3.0" in (result.metadata.get("license") or "")
        assert any(f.check_name == "blocked_license" for f in result.findings)
        assert not any("License: MIT (ALLOWED" in message for message in result.messages)

    def test_spdx_or_expression_in_block_comment_is_blocked(self, tmp_path: Path):
        """`*/` after MIT OR GPL-3.0 must not turn the GPL half into an unknown id."""
        skill_dir = tmp_path / "spdx-js-block"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: spdx-js-block
description: Skill whose SPDX header is inside a JavaScript block comment
---

# SPDX JS
""")
        (skill_dir / "script.js").write_text("/* SPDX-License-Identifier: MIT OR GPL-3.0 */\n")

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "blocked"
        assert "GPL-3.0" in (result.metadata.get("license") or "")
        assert "*/" not in (result.metadata.get("license") or "")
        assert any(f.check_name == "blocked_license" for f in result.findings)

    def test_spdx_inline_block_comment_with_code_suffix_is_blocked(self, tmp_path: Path):
        """Inline `*/` plus trailing code must not leave GPL-3.0 */ attached to the symbol."""
        skill_dir = tmp_path / "spdx-js-inline"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: spdx-js-inline
description: Skill whose SPDX header shares a line with trailing code
---

# SPDX inline
""")
        (skill_dir / "script.js").write_text("/* SPDX-License-Identifier: MIT OR GPL-3.0 */ const x = 1;\n")

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "blocked"
        assert "GPL-3.0" in (result.metadata.get("license") or "")
        assert "*/" not in (result.metadata.get("license") or "")
        assert any(f.check_name == "blocked_license" for f in result.findings)

    def test_spdx_or_expression_in_html_comment_is_blocked(self, tmp_path: Path):
        """`-->` after MIT OR GPL-3.0 must not hide the GPL half."""
        skill_dir = tmp_path / "spdx-html-comment"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: spdx-html-comment
description: Skill whose SPDX header is inside an HTML comment
---

# SPDX HTML
""")
        (skill_dir / "notes.md").write_text("<!-- SPDX-License-Identifier: MIT OR GPL-3.0 -->\n")

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "blocked"
        assert "GPL-3.0" in (result.metadata.get("license") or "")
        assert "-->" not in (result.metadata.get("license") or "")
        assert any(f.check_name == "blocked_license" for f in result.findings)

    def test_spdx_and_expression_with_gpl_is_blocked(self, tmp_path: Path):
        """Apache-2.0 AND GPL-3.0 must evaluate the copyleft half, not only Apache-2.0."""
        skill_dir = tmp_path / "spdx-and-gpl"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: spdx-and-gpl
description: Skill whose only license signal is an SPDX AND expression
---

# SPDX AND
""")
        (skill_dir / "script.py").write_text("# SPDX-License-Identifier: Apache-2.0 AND GPL-3.0\n")

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert any(f.check_name == "blocked_license" for f in result.findings)
        assert result.metadata.get("license_status") != "allowed"

    def test_spdx_or_expression_of_allowed_licenses_passes(self, tmp_path: Path):
        """Compound expressions stay allowed when every symbol is permissive."""
        skill_dir = tmp_path / "spdx-or-mit"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: spdx-or-mit
description: Skill whose SPDX header is MIT OR MIT-0
---

# SPDX OR allowed
""")
        (skill_dir / "script.py").write_text("# SPDX-License-Identifier: MIT OR MIT-0\n")

        result = LicenseValidator().validate(skill_dir)

        assert result.passed
        assert result.metadata.get("license_status") == "allowed"
        assert "MIT OR MIT-0" in (result.metadata.get("license") or "")

    @pytest.mark.parametrize(
        ("filename", "content", "expected"),
        [
            (
                "reference.md",
                "| Check | Header |\n| --- | --- |\n| License | `// SPDX-License-Identifier: GPL-3.0` |\n",
                "GPL-3.0",
            ),
            ("notes.md", "Add `SPDX-License-Identifier: MIT OR GPL-3.0` to each file.\n", "MIT OR GPL-3.0"),
            ("script.py", "# SPDX-License-Identifier: MIT # trailing comment\n", "MIT"),
            ("script.js", "// SPDX-License-Identifier: MIT;\n", "MIT"),
            (
                "script.js",
                "/* SPDX-License-Identifier: GPL-2.0-only WITH Classpath-exception-2.0 */\n",
                "GPL-2.0-only WITH Classpath-exception-2.0",
            ),
            ("script.sh", "# SPDX-License-Identifier: MIT | GPL-3.0\n", "MIT | GPL-3.0"),
        ],
    )
    def test_spdx_header_value_stops_at_enclosing_delimiters(
        self, tmp_path: Path, filename: str, content: str, expected: str
    ):
        """Markdown code/table delimiters and a trailing `;` end the value; a bare `|` does not."""
        source = tmp_path / filename
        source.write_text(content)

        assert LicenseValidator._extract_spdx_from_file(source) == expected

    def test_spdx_header_in_markdown_table_is_blocked(self, tmp_path: Path):
        """A table cell's closing backtick and `|` must not hide GPL-3.0 as an unknown id."""
        skill_dir = tmp_path / "spdx-md-table"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: spdx-md-table
description: Skill whose SPDX header is in a Markdown table
---

# SPDX table
""")
        (skill_dir / "reference.md").write_text(
            "| File | License |\n| --- | --- |\n| tool.py | `SPDX-License-Identifier: MIT OR GPL-3.0` |\n"
        )

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "blocked"
        assert result.metadata.get("license") == "MIT OR GPL-3.0"
        assert any(f.check_name == "blocked_license" for f in result.findings)

    def test_malformed_spdx_header_is_rejected(self, tmp_path: Path):
        """An unbalanced header expression is not allowed after its parenthesis is dropped."""
        skill_dir = tmp_path / "spdx-malformed-header"
        skill_dir.mkdir()
        (skill_dir / "SKILL.md").write_text("""---
name: spdx-malformed-header
description: Skill whose SPDX header has an unbalanced parenthesis
---

# SPDX malformed
""")
        (skill_dir / "script.py").write_text("# SPDX-License-Identifier: (MIT OR Apache-2.0\n")

        result = LicenseValidator().validate(skill_dir)

        assert not result.passed
        assert result.metadata.get("license_status") == "unsupported"
        assert any(f.check_name == "unsupported_license_expression" for f in result.findings)


# =============================================================================
# NO LICENSE / UNKNOWN LICENSE TESTS
# =============================================================================


class TestNoLicenseHandling:
    """Test handling of assets with no license information."""

    def test_no_license_strict_mode(self, skill_with_no_license: Path):
        """Test that missing license fails in strict mode."""
        validator = LicenseValidator(strict_mode=True)
        result = validator.validate(skill_with_no_license)

        assert not result.passed
        assert any("no license" in e.lower() for e in result.errors)

    def test_unknown_license_strict_mode(self, tmp_path: Path):
        """Test that unknown license fails in strict mode."""
        skill_dir = tmp_path / "unknown-strict"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: unknown-strict
description: Skill with unknown license
license: Custom-Weird-License-1.0
---

# Unknown License
""")

        validator = LicenseValidator(strict_mode=True)
        result = validator.validate(skill_dir)

        assert not result.passed
        assert any("not in" in e.lower() and "allowlist" in e.lower() for e in result.errors)


# =============================================================================
# FOLDER VALIDATION TESTS
# =============================================================================


class TestFolderValidation:
    """Test validation of folders containing multiple assets."""

    def test_validates_multiple_skills(self, tmp_path: Path):
        """Test validation of folder with multiple skills."""
        skills_folder = tmp_path / "skills"
        skills_folder.mkdir()

        # Create skill 1 with MIT license
        skill1 = skills_folder / "skill-one"
        skill1.mkdir()
        (skill1 / "SKILL.md").write_text("""---
name: skill-one
description: First skill
license: MIT
---

# Skill One
""")

        # Create skill 2 with Apache license
        skill2 = skills_folder / "skill-two"
        skill2.mkdir()
        (skill2 / "SKILL.md").write_text("""---
name: skill-two
description: Second skill
license: Apache-2.0
---

# Skill Two
""")

        validator = LicenseValidator()
        result = validator.validate(skills_folder)

        assert result.passed
        assert any("2 skill(s)" in m for m in result.messages)


# =============================================================================
# LICENSE NORMALIZATION TESTS
# =============================================================================


class TestLicenseNormalization:
    """Test license ID normalization for comparison."""

    def test_case_insensitive_matching(self, tmp_path: Path):
        """Test that license matching is case-insensitive."""
        skill_dir = tmp_path / "case-test"
        skill_dir.mkdir()

        # Use lowercase 'mit' instead of 'MIT'
        (skill_dir / "SKILL.md").write_text("""---
name: case-test
description: Test case sensitivity
license: mit
---

# Case Test
""")

        validator = LicenseValidator()
        result = validator.validate(skill_dir)

        assert result.passed

    def test_handles_license_suffix(self, tmp_path: Path):
        """Test handling of 'License' suffix in license names."""
        skill_dir = tmp_path / "suffix-test"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: suffix-test
description: Test license suffix
license: MIT License
---

# Suffix Test
""")

        validator = LicenseValidator()
        result = validator.validate(skill_dir)

        # Should normalize "MIT License" to "MIT" and match
        assert result.passed or "MIT" in result.metadata.get("license", "")


# =============================================================================
# DETECTION HELPER TESTS
# =============================================================================


class TestLicenseDetection:
    """Test the LicenseDetection dataclass and helpers."""

    def test_detection_dataclass(self):
        """Test LicenseDetection dataclass creation."""
        detection = LicenseDetection(
            license_id="MIT",
            source="frontmatter",
            confidence="high",
            file_path="SKILL.md",
            details="Found in license field",
        )

        assert detection.license_id == "MIT"
        assert detection.source == "frontmatter"
        assert detection.confidence == "high"
        assert detection.file_path == "SKILL.md"
        assert detection.details == "Found in license field"

    def test_is_file_reference(self):
        """Test file reference detection."""
        validator = LicenseValidator()

        assert validator._is_file_reference("See LICENSE.txt")
        assert validator._is_file_reference("Refer to COPYING")
        assert validator._is_file_reference("see license.md")
        assert not validator._is_file_reference("MIT")
        assert not validator._is_file_reference("Apache-2.0")


# =============================================================================
# EDGE CASES AND ERROR HANDLING
# =============================================================================


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_license_file(self, tmp_path: Path):
        """Test handling of empty LICENSE file."""
        skill_dir = tmp_path / "empty-license"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: empty-license
description: Skill with empty license file
---

# Empty License
""")

        (skill_dir / "LICENSE").write_text("")

        validator = LicenseValidator()
        result = validator.validate(skill_dir)

        # Should handle gracefully - likely warn about unknown license
        assert len(result.warnings) > 0 or len(result.errors) > 0

    def test_binary_file_handling(self, tmp_path: Path):
        """Test that binary files don't cause crashes during SPDX scanning."""
        skill_dir = tmp_path / "binary-skill"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: binary-skill
description: Skill with binary files
---

# Binary Skill
""")

        # Create a binary file
        (skill_dir / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

        validator = LicenseValidator()
        result = validator.validate(skill_dir)

        # Should not crash
        assert result is not None

    def test_nonexistent_path(self, tmp_path: Path):
        """Test handling of non-existent path."""
        validator = LicenseValidator()
        nonexistent = tmp_path / "does-not-exist"

        # Should handle gracefully
        result = validator.validate(nonexistent)
        assert not result.passed or len(result.warnings) > 0

    def test_malformed_frontmatter(self, tmp_path: Path):
        """Test handling of malformed YAML frontmatter."""
        skill_dir = tmp_path / "malformed"
        skill_dir.mkdir()

        (skill_dir / "SKILL.md").write_text("""---
name: malformed
description: [invalid: yaml: here
license: MIT
---

# Malformed
""")

        validator = LicenseValidator()
        result = validator.validate(skill_dir)

        # Should handle parse error gracefully
        assert result is not None


# =============================================================================
# INTEGRATION WITH EXISTING VALIDATORS
# =============================================================================


class TestValidatorIntegration:
    """Test integration with existing validator patterns."""

    def test_metadata_population(self, skill_with_mit_license: Path):
        """Test that validation populates metadata correctly."""
        validator = LicenseValidator()
        result = validator.validate(skill_with_mit_license)

        assert "license" in result.metadata
        assert "license_status" in result.metadata
        assert "license_source" in result.metadata
