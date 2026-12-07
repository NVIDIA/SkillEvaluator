# Third-Party Notices

This file lists the direct third-party Python dependencies declared by this
distribution. `pyproject.toml` defines the dependency groups, and `uv.lock`
records the exact resolved dependency set used for this release.

| Dependency group | Packages and licenses |
| --- | --- |
| Base | Bandit (Apache-2.0), Click (BSD-3-Clause), IDNA (BSD-3-Clause), Jinja2 (BSD-3-Clause), JSON5 (Apache-2.0), Markdown-It-Py (MIT), Packaging (Apache-2.0 or BSD-2-Clause), pathspec (MPL-2.0), Pydantic (MIT), PyYAML (MIT), regex (Apache-2.0 AND CNRI-Python), Rich (MIT), uv (Apache-2.0 or MIT) |
| LLM | aiohttp (Apache-2.0 AND MIT), Anthropic (MIT), Boto3 (Apache-2.0), filelock (MIT), fsspec (BSD-3-Clause), LiteLLM (MIT), multidict (Apache-2.0), OpenAI (Apache-2.0), urllib3 (MIT) |
| Tier 3 | Harbor (Apache-2.0), MCP (MIT), OAuthLib (BSD-3-Clause), PyJWT (MIT), python-dotenv (BSD-3-Clause) |
| Security | certifi (MPL-2.0), filelock (MIT), msgpack (Apache-2.0), pip (MIT), pip-audit (Apache-2.0), urllib3 (MIT) |
| Registry overlap | Psycopg (LGPL-3.0-only) |
| Dashboard | Streamlit (Apache-2.0), urllib3 (MIT) |

## Registry overlap driver wheels

The `registry` extra installs Psycopg and the platform-specific
`psycopg-binary` wheel. The binary wheel's Python extension is
LGPL-3.0-only. The bundled PostgreSQL client library, `libpq`, uses the
PostgreSQL License. The bundled OpenSSL 3 libraries, `libssl` and
`libcrypto`, use Apache-2.0.
[Psycopg binary installation](https://www.psycopg.org/psycopg3/docs/basic/install.html#binary-installation) ·
[PostgreSQL License](https://www.postgresql.org/about/licence/) ·
[OpenSSL License](https://openssl-library.org/source/license/)

## Embedded report charts

Tier 3 HTML reports include Chart.js 4.5.1 and its bundled @kurkle/color 0.3.2
(MIT). The wheel and source distribution retain the full licenses in
`skillevaluator/reporting/assets/`; generated chart-bearing HTML reports also
include both full license texts. The asset README records the public upstream
sources, original SRI verification, digests, removal of the source-map
reference and normalization to one final newline. No other changes were made
to the bundle.

### Chart.js 4.5.1

The MIT License (MIT)

Copyright (c) 2014-2024 Chart.js Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### @kurkle/color 0.3.2

The MIT License (MIT)

Copyright (c) 2018-2021 Jukka Kurkela

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Tier 1 CI container

The optional `ci/Dockerfile.tier1` image also installs these standalone scanners;
they are not included in the SkillEvaluator wheel. Their upstream sources and
licenses are available at the pinned revisions below. Python package license
metadata remains in the image's scanner environments; the Gitleaks binary's
license is retained at `/usr/local/share/licenses/gitleaks/LICENSE`.

| Tool | Pinned source | License |
| --- | --- | --- |
| Semgrep | [v1.182.0](https://github.com/semgrep/semgrep/tree/v1.182.0) | LGPL-2.1 |
| SkillSpector | [c323ad4](https://github.com/NVIDIA/SkillSpector/tree/c323ad4c43e3c8f2de051572cc25b2711d11e648) | Apache-2.0 |
| Gitleaks | [v8.30.0](https://github.com/gitleaks/gitleaks/tree/v8.30.0) | MIT |

The SkillEvaluator distribution includes SkillSpector 2.13.7's OpenAI model
registry under Apache-2.0 at
`skillevaluator/config/skillspector-openai-model-registry.yaml`. Its SHA-256
is `6b4ac66470037cf7d10eb530011aee496bb965e57d79403ed49efe1b42a32bb5`.
[Upstream registry](https://github.com/NVIDIA/SkillSpector/blob/c323ad4c43e3c8f2de051572cc25b2711d11e648/src/skillspector/providers/openai/model_registry.yaml)

## Tier 3 CI container

The Tier 3 controller includes these Apache-2.0 tools from the digest-pinned
official Docker CLI image.

| Tool | Upstream release |
| --- | --- |
| Docker CLI | [v29.10.1](https://github.com/docker/cli/tree/v29.10.1) |
| Docker Buildx | [v0.39.1](https://github.com/docker/buildx/tree/v0.39.1) |
| Docker Compose | [v5.8.0](https://github.com/docker/compose/tree/v5.8.0) |

### Docker CLI upstream NOTICE

```text
Docker
Copyright 2012-2017 Docker, Inc.

This product includes software developed at Docker, Inc. (https://www.docker.com).

This product contains software (https://github.com/creack/pty) developed
by Keith Rarick, licensed under the MIT License.

The following is courtesy of our legal counsel:


Use and transfer of Docker may be subject to certain restrictions by the
United States and other governments.
It is your responsibility to ensure that your use and/or transfer does not
violate applicable laws.

For more information, see https://www.bis.doc.gov

See also https://www.apache.org/dev/crypto.html and/or seek legal counsel.
```

### Docker Compose upstream NOTICE

```text
Docker Compose V2
Copyright 2020 Docker Compose authors

This product includes software developed at Docker, Inc. (https://www.docker.com).
```

## Unicode security data

`src/skillevaluator/publication_text.py` contains Unicode 15.1 general-category
ranges and a generated subset of the Unicode 17.0.0 `confusables.txt` data used
by Unicode Technical Standard #39.

UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY DOWNLOADING,
INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR SOFTWARE, YOU
UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE TERMS AND CONDITIONS
OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT DOWNLOAD, INSTALL, COPY,
DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a copy of
data files and any associated documentation (the "Data Files") or software and
any associated documentation (the "Software") to deal in the Data Files or
Software without restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, and/or sell copies of the Data Files
or Software, and to permit persons to whom the Data Files or Software are
furnished to do so, provided that either (a) this copyright and permission
notice appear with all copies of the Data Files or Software, or (b) this
copyright and permission notice appear in associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF THIRD
PARTY RIGHTS. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS
NOTICE BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL
DAMAGES, OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING
OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA FILES OR
SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall not be
used in advertising or otherwise to promote the sale, use or other dealings in
these Data Files or Software without prior written authorization of the
copyright holder.
