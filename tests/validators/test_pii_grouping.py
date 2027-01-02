# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PII findings are grouped by matched value, not repeated per line.

A doc-heavy skill repeating the same placeholder address produced 76
near-identical PII errors for 22 unique addresses; the report must show
one finding per (check, matched value) with an occurrence count and the
line list, so repeated values read as one row instead of pages of noise.
"""

import csv
import json
import random
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from skillevaluator.config import load_pii_patterns
from skillevaluator.validators import base
from skillevaluator.validators.security import SecurityValidator

_SLASH_COMMENT_SOURCES = (".c", ".cc", ".cpp", ".cu", ".go", ".java", ".js", ".jsx", ".rs", ".ts", ".tsx")
_SOURCE_EXTENSIONS = (*_SLASH_COMMENT_SOURCES, ".rb")
# Package file suffixes, besides .7z, .whl, .zip and .tar.gz, that exempt an IPv4-shaped release number.
_PACKAGE_SUFFIXES = "apk conda crate deb egg gem jar nupkg rpm tgz tbz2 txz tar.bz2 tar.xz tar.zst"
# A wheel file name whose six compressed platform tags end the suffix 148 characters after the version.
_LONG_WHEEL = "pkg-1.2.3.4-cp312-cp312-" + ".".join(f"manylinux_2_{minor}_x86_64" for minor in range(17, 23)) + ".whl"
# A card-shaped number that stands in for a timestamp or digest, and a card number.
_TS = "4532100000000007"
_CARD = "4532015112830366"


_GPS_PAIR = re.compile(load_pii_patterns()["gps_coordinates"][0]["pattern"])
_PAIR = "1.2345, 6.7890"
_TECHNICAL_LABELS = [
    *("waypoint", "waypoints", "pose translation", "poseTranslation", "pose_translation", "vector", "scale", "Scale"),
    *("quaternion", "calibration", "roi", "ROIs", "poses", "x y", "u v", "x  y", "texture coordinates"),
    *("uvCoordinates", "uv_coordinates", "robot-coordinates", "coordinates=", "coordinate =", "camera coordinate"),
]
_SOFT_CUES = ["location", "office", "address", "addresses", "degrees", "\u00b0", "homeLocation", "location2"]
_OTHER_WORDS = [*("lat", "gps", "latitude", "geo:", "gpsCoords", "text", "id", "item", "x", "y", "u", "v"), "row"]
_EDGE_CASES = (
    # A label that touches the digit before it labels the next pair only. One set off by a blank, a tab or an
    # underscore labels every pair after it up to the next separator.
    *(
        (line.replace("{p}", _PAIR), ("a.csv",), lacking)
        for line, lacking in (
            ("location {p}scale {p}, {p}", [False, True, False]),
            ("location {p}poseTranslation {p}, {p}", [False, True, False]),
            ("location {p}x y {p}, {p}", [False, True, False]),
            ("location {p}u v {p}, {p}", [False, True, False]),
            ("location {p}Scale {p}, {p}", [False, True, False]),
            ("location {p} x y {p}, {p}", [False, True, True]),
            ("location {p}\tscale {p}, {p}", [False, True, True]),
            ("location {p}_scale {p}, {p}", [False, True, True]),
            ("location scale {p}, {p}", [True, True]),
            # The text after a separator is read on its own, from its first character.
            ("location;scale {p}|u v {p}, {p}", [True, False, True]),
            ("location {p};{p}scale {p}, {p}", [False, False, True, False]),
        )
    ),
    # A table of embeddings that keeps its text: a soft cue in a row, or in the file name, cues the row and the two
    # rows after it.
    (f"1,the office,{_PAIR},{_PAIR}", ("emb.csv",), [False, False]),
    (f"1,plain,{_PAIR},{_PAIR}", ("office_emb.csv",), [False, False]),
    (f"3,plain,{_PAIR},{_PAIR}", ("emb.csv", "1,home address,x", f"2,plain,{_PAIR},{_PAIR}"), [False, False]),
    (f"4,plain,{_PAIR},{_PAIR}", ("emb.csv", f"2,plain,{_PAIR},{_PAIR}", f"3,plain,{_PAIR},{_PAIR}"), [True, True]),
    (f"2,pose,{_PAIR},{_PAIR}", ("emb.csv", "1,degrees,x"), [True, True]),
)


def _reference_lacks_geospatial_context(line: str, context: str, pair_start: int, label_start: int) -> bool:
    """Whether the pair at *pair_start* has no geospatial cue, by reading the text since the last separator again.

    The plain statement of the rule: it searches the whole line, and the whole text since the last ``;`` or ``|``, for
    each pair, so a row of many pairs costs the square of its width. The production code must give the same answers.
    """
    cls = SecurityValidator
    local = cls._cue_text_variants(line)
    between = line[label_start:pair_start]
    tail = between[max(between.rfind(";"), between.rfind("|")) + 1 :]
    tail_variants = cls._cue_text_variants(tail)
    if cls._search_cue(cls._GPS_SOFT_CONTEXT_PATTERN, tail_variants) or cls._search_cue(
        cls._GPS_STRONG_CONTEXT_PATTERN, tail_variants
    ):
        between = tail
    label = cls._cue_text_variants(between)
    nearby = cls._cue_text_variants(context)
    if cls._search_cue(cls._GPS_STRONG_CONTEXT_PATTERN, local):
        return False
    inherits_technical_label = False
    if label_start and ";" not in line[label_start:pair_start] and "|" not in line[label_start:pair_start]:
        previous_separator = max(line.rfind(";", 0, label_start), line.rfind("|", 0, label_start))
        previous_label = cls._cue_text_variants(line[previous_separator + 1 : label_start])
        inherits_technical_label = cls._search_cue(
            cls._TECHNICAL_COORDINATE_CONTEXT_PATTERN, previous_label
        ) or cls._search_cue(cls._TECHNICAL_VECTOR_CONTEXT_PATTERN, previous_label)
    if (
        cls._search_cue(cls._TECHNICAL_COORDINATE_CONTEXT_PATTERN, label)
        or cls._search_cue(cls._TECHNICAL_VECTOR_CONTEXT_PATTERN, label)
        or inherits_technical_label
    ):
        return not cls._search_cue(cls._GPS_STRONG_CONTEXT_PATTERN, nearby)
    if cls._search_cue(cls._GPS_SOFT_CONTEXT_PATTERN, local):
        return False
    if cls._search_cue(cls._GPS_STRONG_CONTEXT_PATTERN, nearby):
        return False
    if cls._search_cue(cls._TECHNICAL_COORDINATE_CONTEXT_PATTERN, nearby):
        return True
    return not cls._search_cue(cls._GPS_SOFT_CONTEXT_PATTERN, nearby)


def _reference_lacking(line: str, context: str) -> list[bool]:
    """The reference answer for each GPS-shaped pair on *line*."""
    answers, previous_end = [], 0
    for pair in _GPS_PAIR.finditer(line):
        answers.append(_reference_lacks_geospatial_context(line, context, pair.start(), previous_end))
        previous_end = pair.end()
    return answers


def _random_cases(count: int) -> list[tuple[str, tuple[str, ...], None]]:
    """Rows of up to five segments split at ``;`` or ``|``, each with a label, words and several pairs."""
    rng = random.Random(20261208)

    def decimal() -> str:
        digits = rng.randint(4, 7)
        return f"{rng.choice(['-', '', '+'])}{rng.randint(0, 90)}.{rng.randint(0, 10**digits - 1):0{digits}d}"

    def row() -> str:
        segments = []
        for _ in range(rng.randint(1, 5)):
            parts = [rng.choice(_TECHNICAL_LABELS + _SOFT_CUES + _OTHER_WORDS), rng.choice([" ", ": ", "=", "_", ""])]
            for _ in range(rng.randint(0, 6)):
                if rng.random() < 0.2:
                    parts += [rng.choice(_TECHNICAL_LABELS + _SOFT_CUES + _OTHER_WORDS), rng.choice([" ", ",", "_"])]
                number = f"{decimal()}{rng.choice([',', ', ', ' ', chr(9)])}{decimal()}" if rng.random() < 0.85 else "7"
                parts += [number, rng.choice([", ", ",", " ", "", ";", "|", " | "])]
            segments.append("".join(parts))
        return rng.choice([";", "|", "; ", " | ", ","]).join(segments)

    names = ("a.csv", "emb.csv", "location_data.csv", "office.csv", "gps_points.csv", "uv coordinates.csv")
    return [
        (line, (rng.choice(names), *(row() for _ in range(rng.randint(0, 2)))), None)
        for line in (row() for _ in range(count))
    ]


@pytest.fixture
def skill_with_repeated_emails(tmp_path) -> Path:
    skill = tmp_path / "mail-skill"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: mail-skill\ndescription: mail helper\n---\n")
    workflows = skill / "workflows"
    workflows.mkdir()
    (workflows / "guide.md").write_text(
        "Intro line without addresses.\n"
        "Contact boss@company.com for approval.\n"
        "Escalate to boss@company.com when urgent.\n"
        "CC alice@company.com on the thread.\n"
        "Archive mail from boss@company.com monthly.\n"
    )
    return skill


def _email_findings(result):
    return [f for f in result.findings if f.check_name == "emails"]


class TestPiiGroupingByValue:
    @pytest.mark.parametrize("as_file", [True, False])
    def test_mdc_rule_and_workflow_pii_is_scanned(self, tmp_path, as_file):
        rule = tmp_path / "instructions.mdc"
        rule.write_text("---\ndescription: Contact rule\n---\nContact boss@company.com.\n", encoding="utf-8")
        target = rule if as_file else tmp_path
        result = SecurityValidator().validate_pii_only(target)
        assert "boss@company.com" in {f.metadata.get("matched_value") for f in _email_findings(result)}

    def test_clean_mdc_has_no_pii(self, tmp_path):
        rule = tmp_path / "clean.mdc"
        rule.write_text("Respond briefly and use the configured contact directory.\n", encoding="utf-8")
        assert SecurityValidator().validate_pii_only(rule).passed

    @pytest.mark.parametrize(
        "url",
        [
            *(
                f"{scheme}://svc:hunter2@db.internal/app"
                for scheme in ("mongodb+srv", "postgresql+psycopg2", "postgresql+asyncpg", "mysql+pymysql", "rediss")
            ),
            "redis://:hunter2@cache.internal:6379/0",
            # A literal beside, inside or instead of a variable is still a password.
            "postgresql://$DB_USER:hunter2@db.internal/app",
            "postgresql://svc:${DB_PASSWORD:-hunter2}@db.internal/app",
            "postgresql://svc:${PREFIX}hunter2@db.internal/app",
            "postgresql://svc:$ecret-hunter2@db.internal/app",
            "postgresql://svc:{hunter2@db.internal/app",
            "postgresql://$DB_USER:$DB_PASSWORD@a/app postgresql://svc:hunter2@b/app",
            "postgresql://svc:$ecrethunter@db.internal/app",
            "postgresql://svc:$password1@db.internal/app",
            "postgresql://svc:$Password@db.internal/app",
            "postgresql://svc:$SuperSecret@db.internal/app",
            "postgresql://svc:%(prefix)shunter2@db.internal/app",
            "postgresql://svc:[prefix]hunter2@db.internal/app",
            "postgresql://svc:****hunter2@db.internal/app",
            "postgresql://svc:!@#hunter2@db.internal/app",
            "postgresql://svc:!@#$%^&*()@db.internal/app",
            *(f"postgresql://svc:{text}@db.internal/app" for text in ("[hunter2!]", "<hunter2!>", "%(hunter2!)s")),
            *(f"postgresql://svc:*{sign}*@db.internal/app" for sign in "!#$%&=?-_{}"),
            "postgresql://svc:***@hun#ter2@db.internal/app",
            "postgresql://svc:$DB_PASSWORD@hunt.!#$%&^*+~-er2@db.internal/app",
            "postgresql://svc:{{ .Values.password | default 'hunter2' }}@db.internal/app",
            # The value of a positional template can sit on the same line.
            "postgresql://svc:%s@db.internal/app' % 'hunter2'",
            "postgresql://svc:{}@db.internal/app'.format('hunter2')",
            # A Unix socket URL has no host.
            "postgresql+psycopg2://admin:hunter22@/app?host=/run/db",
            # A JDBC URL has the password in a parameter, with or without a port.
            "jdbc:mysql://db.internal/app?user=svc&password=hunter2",
            "jdbc:mysql://db.internal/app?user=svc&password=$ecret-hunter2",
            "jdbc:sqlserver://db.internal:1433;databaseName=app;user=svc;Password=hunter2;encrypt=true",
            "jdbc:oracle:thin:@//db.internal:1521/app?password=hunter2",
            "jdbc:mysql://db.internal/app?user=svc&passwd=hunter2",
            "jdbc:mysql://db.internal/app?user=svc&pwd=hunter2",
            # Some drivers take a token.
            "jdbc:sqlserver://db.internal:1433/app;accessToken=hunter2",
            "jdbc:databricks://dbc.internal:443/default;AuthMech=11;Auth_AccessToken=hunter2",
            "jdbc:databricks://dbc.internal:443/default;AuthMech=11;OAuth2ClientId=svc;OAuth2Secret=hunter2",
            "jdbc:snowflake://acct.internal:443/db?token=hunter2",
            "jdbc:postgresql://a/app?password=${DB_PASSWORD} or jdbc:postgresql://b/app?password=hunter2",
            # Or next to it, as another argument or key.
            'DriverManager.getConnection("jdbc:postgresql://db.internal/app", "svc", "hunter2")',
            "flyway -url=jdbc:postgresql://db.internal/app -user=svc -password=hunter2 migrate",
            'sqoop import --connect "jdbc:mysql://db.internal/app" --username svc --password hunter2',
            '{"url": "jdbc:postgresql://db.internal/app", "user": "svc", "password": "hunter2"}',
            '["--url", "jdbc:mysql://db.internal/app", "--user", "svc", "--password", "hunter2"]',
            "DB_URL=jdbc:postgresql://db.internal/app DB_PASSWORD=hunter2",
            'DB_URL="jdbc:postgresql://db.internal/app" DB_PASSWORD=hunter2',
            "sqoop import --connect jdbc:mysql://db.internal/app --username svc --password hunter2 --table orders",
            "spark-submit --options url=jdbc:mysql://db.internal/app,user=svc,password=hunter2",
            'read.option("url", "jdbc:mysql://db.internal/app").option("password", "hunter2")',
            'url = "jdbc:mysql://" + host + "/app?user=svc&password=hunter2"',
            'docker run -e "DB_URL=jdbc:postgresql://db.internal:5432/app" -e "DB_PASSWORD=hunter2" app',
            '["DB_URL=jdbc:postgresql://db.internal:5432/app", "DB_PASSWORD=hunter2"]',
            "kubectl create secret generic db --from-literal=url=jdbc:postgresql://db.internal:5432/app --from-literal=password=hunter2",
            "tool --url jdbc:postgresql://db.internal:5432/app --db-password hunter2",
            "liquibase --url jdbc:postgresql://db.internal:5432/app --username svc --password hunter2 update",
            'dataSource("jdbc:postgresql://db.internal:5432/app", "svc", "hunter2")',
            'Sql.newInstance("jdbc:postgresql://db.internal:5432/app", "svc", "hunter2", "org.postgresql.Driver")',
            'dbConnect(drv, "jdbc:postgresql://db.internal:5432/app", "svc", "hunter2")',
            # A default is a literal.
            "jdbc:postgresql://db.internal/app?password=${env:DB_PASSWORD:-hunter2}",
        ],
    )
    def test_database_url_with_a_password_is_reported(self, tmp_path, url):
        (tmp_path / "SKILL.md").write_text(f"Connect with {url}\n", encoding="utf-8")
        result = SecurityValidator().validate_pii_only(tmp_path)
        assert not result.passed
        assert "database_credentials" in {f.check_name for f in result.findings}

    @pytest.mark.parametrize(
        "password",
        [
            "$DB_PASSWORD",
            "${DB_PASSWORD}",
            "${process.env.DB_PASSWORD}",
            "${{ secrets.DB_PASSWORD }}",
            "{{ db_password }}",
            "{password}",
            "{quote_plus(cfg.password)}",
            "{os.environ['DB_PASSWORD']}",
            '{os.getenv("DB_PASSWORD")}',
            "<your-password>",
            "$db_password",
            "$dbPassword",
            "$_secret",
            "{{ .Values.password }}",
            "{{- $.Values.db.password | urlquery -}}",
            "%(password)s",
            "[YOUR-DATABASE-PASSWORD]",
            "****",
        ],
    )
    def test_database_url_whose_password_is_a_variable_is_clean(self, tmp_path, password):
        text = f"Use postgresql://app:{password}@db.internal/app or postgresql://app:{password}@/app?host=/run/db\n"
        text += f'{{"url":"postgresql://app:{password}@db","owner":"svc@web"}}\n'
        # The URL ends here, so the next "@" is not a part of it.
        text += "".join(f"postgresql://app:{password}@db{end}svc@web\n" for end in "/?,;:='`|<>()[]{}\\ ")
        # Search patterns for such URLs.
        text += "grep -E 'postgres://[^:]+:[^@]+@|mysql://.*:.*@' .env\n"
        text += r"sed 's#postgres://\([^:]*\):\([^@]*\)@#postgres://***@#' .env" + "\n"
        # Without a password, a JDBC URL is only an address.
        text += (
            f"Use jdbc:postgresql://localhost:5432/app or jdbc:mysql://db.internal:3306/app?password={password}&ssl=1\n"
        )
        (tmp_path / "SKILL.md").write_text(text, encoding="utf-8")
        assert SecurityValidator().validate_pii_only(tmp_path).passed

    @pytest.mark.parametrize(
        "line",
        [
            # A sentence about a password.
            "JDBC: host, port, user and password: all required.",
            "- **JDBC:** needs a URL, a user and a password: ask the DBA.",
            "Connect to jdbc:postgresql://db.internal/app, user: svc, password: see Vault.",
            "Connect to `jdbc:postgresql://db.internal/app`, user: `DB_USER`, password: `DB_PASSWORD`.",
            "Use jdbc:postgresql://db.internal/app with --user and --password to log in.",
            "Use jdbc:postgresql://db.internal/app with --password and --user, or --password or --token.",
            'Set "url=jdbc:postgresql://db.internal/app" and "password=the one from Vault".',
            # A call or list whose third string is something else.
            'spark.read.jdbc("jdbc:postgresql://db.internal/app", "public.orders", "id", 0, 100, 4, props)',
            'df.write.jdbc("jdbc:postgresql://db.internal/app", "public.orders", "append", props)',
            '["jdbc:postgresql://db.internal/app", "public.users", "org.postgresql.Driver"]',
            '["org.xerial:sqlite-jdbc:3.45.1.0", "io.delta:delta-spark_2.12:3.1.0", "org.apache.spark:spark-avro_2.12:3.5.0"]',
            '`jdbc:postgresql://db.internal/app` needs "user", "password", "driver" and "url".',
            # Code that reads the password from somewhere else.
            'connect("jdbc:postgresql://db.internal/app", user="svc", password=os.environ["DB_PASSWORD"])',
            'connect("jdbc:postgresql://db.internal/app",user=user,password=password)',
            '{ url: "jdbc:postgresql://db.internal/app", password: process.env.DB_PASSWORD }',
            'DriverManager.getConnection("jdbc:postgresql://db.internal/app", "svc", System.getenv("DB_PASSWORD"))',
            'url = "jdbc:mysql://"+host+"/app?user="+user+"&password="+password+"&useSSL=true"',
            'DB_URL="jdbc:postgresql://db.internal/app" DB_PASSWORD=$(cat /run/secrets/db) ./run.sh',
            "docker run -e DB_URL=jdbc:postgresql://db.internal/app -e DB_PASSWORD=${DB_PASSWORD:?not set} app",
            "flyway -url=jdbc:postgresql://db.internal/app -password=$env:DB_PASSWORD migrate",
            "flyway -url=jdbc:postgresql://db.internal/app -password=%DB_PASSWORD% migrate",
            "sqoop import --connect jdbc:mysql://db.internal/app --username svc --password-file /user/svc/pw",
            'flyway -url=jdbc:postgresql://db.internal/app -password="$3" migrate',
            'tool --url jdbc:postgresql://db.internal/app --password "${env:DB_PASSWORD}"',
            '{"url": "jdbc:postgresql://db.internal/app", "password": "${file:/etc/kafka/db.properties:password}"}',
            'connect("jdbc:postgresql://db.internal/app", password: "#{password}")',
            "jdbc:snowflake://acme.snowflakecomputing.com/?user=svc&passcodeInPassword=on",
            # A placeholder.
            "jdbc:postgresql://db.internal/app?user=svc&password=[YOUR-PASSWORD]",
            "jdbc:mysql://(host=db.internal,user=svc,password=...)/app",
            # A minified file is one long line, and the redactor limits the size of a match.
            pytest.param('x("jdbc:mysql");' + "a=b;" * 80_000 + 'g("a","b","c");', id="long-line"),
            pytest.param(
                'x("jdbc:mysql://db/app");' + "a=b;" * 80_000 + 'f({password:"abc"});', id="long-line-password"
            ),
        ],
    )
    def test_jdbc_url_without_a_literal_password_is_clean(self, tmp_path, line):
        (tmp_path / "SKILL.md").write_text(f"{line}\n", encoding="utf-8")
        assert SecurityValidator().validate_pii_only(tmp_path).passed

    @pytest.mark.parametrize(
        "line",
        [
            'PGPASSWORD="$POSTGRES_PASSWORD" psql -U app',
            'password="$postgres_password"',
            *(f'password="$database_service_{word}"' for word in ("pw", "secret", "token", "cred")),
            *(f'password="$POSTGRES_PASSWORD"{end}next' for end in ",;&|)]}<>`"),
            "print('API_KEY=\"{litellm_api_key}\"\\n')",
            "echo 'export CI_API_KEY=\"$OPENROUTER_API_KEY\"' >> ~/.bashrc",
            '$env:CI_API_KEY = "$env:ANTHROPIC_API_KEY"',
            "password: '{{ vault_db_password }}'",
            'password: "{{- $.Values.db.password | b64enc -}}"',
            "cmd = f'mysqldump --password=\"{database_password}\" app'",
            "sql = 'SET PASSWORD = \"%(database_password)s\"'",
            'authToken="<participant_auth_token>"',
            'export DB_PASSWORD="op://app-prod/db/password"',
            'export DB_PASSWORD="op://app-prod/db/login/password"',
            'export NPM_AUTH_TOKEN="op://app-prod/npm/one-time password?attribute=otp"',
            'api_key: "{{ op://Private/Anthropic/credential }}"',
            'gcloud builds triggers create webhook --secret="projects/<PROJECT_ID>/secrets/<NAME>/versions/1"',
            'export DB_PASSWORD="op://<vault>/<item>/[section/]<field>"',
            *(
                f'secret = "{start}/{name}{middle}/{name}"'
                for start, middle in (("op://app-prod/db", ""), ("projects/p/secrets", "/versions"))
                for name in ("%s", "%v", "%d_key", "{}", "{{ name }}", "<NAME>", "[NAME]", "#{name}", "db-$NAME", "...")
            ),
        ],
    )
    def test_reference_to_a_secret_is_clean(self, tmp_path, line):
        (tmp_path / "SKILL.md").write_text(f"{line}\n", encoding="utf-8")
        assert SecurityValidator().validate_pii_only(tmp_path).passed

    @pytest.mark.parametrize(
        "line",
        [
            # A literal beside, inside or instead of a reference is still a secret.
            'password="$DB_PREFIX-hunter2hunter2"',
            'password="hunter2$ANTHROPIC_API_KEY"',
            'password="$POSTGRES_PASSWORD"hunter2',
            "password=\"$POSTGRES_PASSWORD\"'hunter2'",
            'auth_token="$CI_REGISTRY_USER":hunter2hunter2',
            'password="$POSTGRES_PASSWORD" api_key="hunter2hunter2hunter2"',
            'password="$ecret-hunter2hunter2"',
            'password="$Password_hunter"',
            'password="$correcthorsebattery"',
            'password="$database_password1"',
            'password="{hunter2hunter2hunter2"',
            'password="{{ prefix }}hunter2hunter2"',
            'password="<name>hunter2hunter2"',
            'password="%(prefix)shunter2hunter2"',
            'password="hunter2 op://app/db/password"',
            'password="op://app/hunter2hunter2"',
            'password="op://app/db/login/password/hunter2"',
            'password: "{{ op://app/db/user }}hunter2hunter2"',
            'password: "op://app/db/user }}hunter2hunter2"',
            *(
                f'password="{start}{text}hunter2hunter2"'
                for start in ("op://app/reg/user", "projects/p/secrets/n", "projects/p/secrets/n/versions/1")
                for text in (*":;,@#%[]{}<>", "%s")
            ),
            *(
                f'password="{start}/[x];hunter2hunter2[y]"'
                for start in ("op://app/reg", "projects/p/secrets", "projects/p/secrets/n/versions")
            ),
            'password="projects/hunterhunter"',
            'password="projects/p/secrets/n hunter2hunter2"',
            'password="projects/p/secrets/n/versions/1 hunter2hunter2"',
            'password="projects/p/secrets/s/versions/s/secrets"',
            'password="projects/p/secrets/s/secrets"',
        ],
    )
    def test_literal_secret_beside_a_reference_is_reported(self, tmp_path, line):
        (tmp_path / "SKILL.md").write_text(f"{line}\n", encoding="utf-8")
        result = SecurityValidator().validate_pii_only(tmp_path)
        assert not result.passed
        assert "hardcoded_secrets" in {f.check_name for f in result.findings}

    def test_mdc_headings_and_slash_lines_are_scanned_like_markdown(self, tmp_path):
        rule = tmp_path / "escalation.mdc"
        rule.write_text(
            "---\ndescription: Escalation rule\n---\n# Escalate to lead@company.com\n// Owner: owner@company.com\n",
            encoding="utf-8",
        )
        found = {f.metadata.get("matched_value") for f in _email_findings(SecurityValidator().validate_pii_only(rule))}
        assert {"lead@company.com", "owner@company.com"} <= found

    @pytest.mark.parametrize(
        ("name", "text", "reported"),
        [
            *((f"run{ext}", 'owner = "dev@acme-corp.io"\n', {"dev@acme-corp.io": 1}) for ext in _SOURCE_EXTENSIONS),
            ("tool", "#!/usr/bin/env python3\nowner = 'dev@acme-corp.io'\n", {"dev@acme-corp.io": 2}),
            ("tool", "#!/bin/sh\nOWNER=dev@acme-corp.io\n", {"dev@acme-corp.io": 2}),
            ("tool", "#!/usr/bin/env -S python3.12 -u\nowner = 'e1@acme-corp.io'\n", {"e1@acme-corp.io": 2}),
            ("tool", "#! /usr/bin/zsh\nOWNER=z1@acme-corp.io\n", {"z1@acme-corp.io": 2}),
            ("a.js", "// c1@acme-corp.io\n/* b1@acme-corp.io */\n", {"b1@acme-corp.io": 2}),
            ("a.c", '#define OWNER "d1@acme-corp.io"\n// c1@acme-corp.io\n', {"d1@acme-corp.io": 1}),
            *(
                (f"a{ext}", "// c1@acme-corp.io\n# h1@acme-corp.io\n", {"h1@acme-corp.io": 2})
                for ext in _SLASH_COMMENT_SOURCES
            ),
            ("a.rb", "# c1@acme-corp.io\n// r1@acme-corp.io\n", {"r1@acme-corp.io": 2}),
            ("a.txt", "# c1@acme-corp.io\n// c2@acme-corp.io\n", {}),
            ("tool", '#!/usr/bin/python3\n# c1@acme-corp.io\n"""\n# s1@acme-corp.io\n"""\n', {"s1@acme-corp.io": 4}),
            ("tool", "#!/bin/bash\n# c1@acme-corp.io\ncat <<EOF\n# h1@acme-corp.io\nEOF\n", {"h1@acme-corp.io": 4}),
            ("tool", "#!/usr/bin/env LC_ALL=C python3\nowner = 'v1@acme-corp.io'\n", {"v1@acme-corp.io": 2}),
            (".bootstrap", "#!/bin/sh\nOWNER=d1@acme-corp.io\n", {"d1@acme-corp.io": 2}),
            ("tool", "#!/usr/bin/env".ljust(253) + "zsh\nOWNER=z2@acme-corp.io\n", {"z2@acme-corp.io": 2}),
            ("tool", "#!/usr/bin/env node\nowner = 'n1@acme-corp.io'\n", {}),
            ("tool", "#!/bin/ksh\nOWNER=k1@acme-corp.io\n", {}),
            ("tool", "# /bin/sh\nOWNER=h2@acme-corp.io\n", {}),
            ("tool", "#!/usr/bin/env\npython3\nowner = 'n2@acme-corp.io'\n", {}),
            # An IPv4-shaped release number in a package file name is exempt however many compressed platform tags
            # follow it (up to a 255-character file name), and so is the same number in the directory above the file.
            ("a.md", f"Install [the wheel](https://files.example.com/dist/{_LONG_WHEEL}).\n", {}),
            ("a.txt", f"https://files.example.com/releases/1.2.3.4/{_LONG_WHEEL}?v=1#frag\n", {}),
            ("a.txt", "dist/" + "pkg-1.2.3.4-".ljust(251, "x") + ".whl\n", {}),
            ("a.txt", "package-4.5.1.2.7z and PACKAGE-4.5.1.2.TAR.GZ\n", {}),
            ("a.txt", "pkg-4.5.1.2+cu121-cp312-linux_x86_64.whl\n", {}),
            ("a.txt", "https://files.example.com/dl/4.5.1.2/4.5.1.2/pkg-9.9.9.9.whl\n", {"4.5.1.2": 1}),
            # The search stops 512 characters after the value.
            ("a.txt", "package-4.5.1.2-" + "x" * 507 + ".whl\n", {}),
            ("a.txt", "package-4.5.1.2-" + "x" * 508 + ".whl\n", {"4.5.1.2": 1}),
            ("a.txt", "Server 4.5.1.2 is down, see " + "x" * 100 + ".whl\n", {"4.5.1.2": 1}),
            ("a.txt", "build-4.5.1.2-linux.tar\n", {"4.5.1.2": 1}),
            ("a.txt", "pkg-\u0661.\u0662.\u0663.\u0664.whl and pkg-\uff11.\uff12.\uff13.\uff14.zip\n", {}),
            ("a.txt", "C:\\pkgs\\4.5.1.2\\pkg-4.5.1.2.whl\n", {}),
            ("a.txt", "".join(f"p-4.5.1.2.{suffix} " for suffix in _PACKAGE_SUFFIXES.split()) + "\n", {}),
            ("a.txt", "dl/4.5.1.2/4.5.1.2x/pkg.whl\n", {"4.5.1.2": 1}),
            ("a.txt", "https://files.example.com/1.2.3.4/a.zip/pkg-1.2.3.4.whl\n", {}),
            ("a.txt", "pkg-4.5.1.2.whl/download\n", {}),
            ("a.txt", "pkg-4.5.1.2-zip\n", {"4.5.1.2": 1}),
            ("a.txt", "dl/4.5.1.2/pkg.whl-4.5.1.2x\n", {"4.5.1.2": 1}),
            ("a.txt", "Download https://files.example.com/pkg-8.8.8.8.whl?v=8.8.8.8\n", {"8.8.8.8": 1}),
            ("tool", "#!/bin/pythonista\nowner = 'p1@acme-corp.io'\n", {}),
            ("tool", "\n#!/bin/sh\nOWNER=l1@acme-corp.io\n", {}),
            ("tool", "#!/usr/bin/env".ljust(254) + "zsh\nOWNER=z3@acme-corp.io\n", {}),
            ("tool.bin", "#!/bin/sh\nOWNER=b1@acme-corp.io\n", {}),
            ("README", "Write to r1@acme-corp.io\n", {}),
            # Delimited data files are read, and a row that starts with # or // is data, not a comment.
            ("a.csv", "name,email\nJane,j1@acme-corp.io\n", {"j1@acme-corp.io": 2}),
            ("a.tsv", "name\temail\nJane\tj2@acme-corp.io\n", {"j2@acme-corp.io": 2}),
            ("a.csv", "name,version\nx,1.5.0.5\n", {"1.5.0.5": 2}),
            (
                "a.csv",
                "id,email\n#1,h1@acme-corp.io\n// 2,s1@acme-corp.io\n",
                {"h1@acme-corp.io": 2, "s1@acme-corp.io": 3},
            ),
            ("a.csv", 'name,note,email\n"Roe, Jane","a\nb",q1@acme-corp.io\n', {"q1@acme-corp.io": 3}),
        ],
    )
    def test_source_and_script_pii_follows_the_language(self, tmp_path, name, text, reported):
        (tmp_path / name).write_text(text, encoding="utf-8")
        result = SecurityValidator().validate_pii_only(tmp_path)
        findings = [f for f in result.findings if f.check_name in {"emails", "ip_addresses"}]
        assert {f.metadata["matched_value"]: f.line_number for f in findings} == reported
        assert {f.file_path for f in findings} <= {name}

    @pytest.mark.parametrize(
        ("name", "text", "reported"),
        [
            ("a.csv", f"id,timestamp,latency\n1,{_TS},12\n", {}),
            # A text file has no header, so the same timestamp is reported there.
            ("a.txt", f"id,timestamp,latency\n1,{_TS},12\n", {_TS: 2}),
            ("a.csv", f"id,latency\n{_TS},12\n", {_TS: 2}),
            # Only the columns that hold the value count, whatever else is in the row.
            ("a.csv", f"id,timestamp,card_number\n1,{_TS},{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"card_number,timestamp\n{_CARD},{_TS}\n", {_CARD: 2}),
            ("a.csv", f"timestamp,card_number\n{_CARD},{_CARD}\n", {_CARD: 2}),
            # The digits of two other columns put together are not the number in the timestamp column.
            ("a.csv", f"a,b,timestamp\n1699999,912345003,{_TS}\n", {}),
            ("a.csv", f"id,card_timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,Card Timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,credit-card-timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,my_card_timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,customerCardTimestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,payment:timestamp\n1,{_TS}\n", {_TS: 2}),
            # A payment word counts inside a longer word, but cc and pan only as whole words.
            ("a.csv", f"id,creditcard_hash\n1,{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"id,cardnumber_digest\n1,{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"id,ccnumber_checksum\n1,{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"id,account_timestamp\n1,{_CARD}\n", {}),
            ("a.csv", f"id,company_checksum\n1,{_CARD}\n", {}),
            ("a.csv", "id,timestamp\n1,bob.k@acme-corp.io\n", {"bob.k@acme-corp.io": 2}),
            ("a.csv", "id,timestamp\n1,123-45-6789\n", {"123-45-6789": 2}),
            # A timestamp or digest word in a header counts in any case and style.
            ("a.csv", f"file,sha256\nx.bin,{_TS}\n", {}),
            ("a.csv", f"id,eventTimestamp\n1,{_TS}\n", {}),
            ("a.csv", f"id,Event_Timestamp_US\n1,{_TS}\n", {}),
            ("a.csv", f"id,event-timestamp\n1,{_TS}\n", {}),
            ("a.csv", f"id,Unix Time\n1,{_TS}\n", {}),
            ("a.csv", f"id,checksum\n1,{_TS}\n", {}),
            ("a.csv", f"id,\u00e9 timestamp\n1,{_TS}\n", {}),
            # It counts anywhere in the header, whatever else the header says, and a padded header counts too.
            *(
                ("a.csv", f"id,{header}\n1,{_TS}\n", {})
                for header in (
                    "timestamp_utc",
                    "Timestamp (UTC)",
                    "timestamp (us)",
                    "timestamp_ms",
                    "timestamps",
                    "time_stamp",
                    "epoch_ms",
                    "epoch_s",
                    "event.timestamp",
                    "sha-256",
                    "sha256sum",
                    "hash_value",
                    "md5",
                    "digest",
                    "unix",
                    "epoch",
                    "microseconds",
                    "nanoseconds",
                    "\ttimestamp\t",
                )
            ),
            # A payment word anywhere in the header, even run together, keeps the number reported.
            ("a.csv", f"id,creditcard_timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,ccnum_hash\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,card.timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,cc.timestamp\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id,created_at\n1,{_TS}\n", {_TS: 2}),
            ("a.csv", f"id;timestamp\n1;{_TS}\n", {_TS: 2}),
            ("a.csv", "id,timestamp\n1,2024-01-15T10:00:00+0530\n", {}),
            ("a.csv", "id,created\n1,2024-01-15T10:00:00+0530\n", {}),
            # The word counts inside a longer word too, so a column named like this is a timestamp or digest column.
            *(
                ("a.csv", f"id,{header}\n1,{_TS}\n", {})
                for header in ("hashtag", "epochs", "unix_user", "digest_recipient", "md5_owner", "checksum_contact")
            ),
            # cc and pan are payment words only as whole words, so a header is split where the case changes first.
            *(
                ("a.csv", f"id,{header}\n1,{_CARD}\n", {_CARD: 2})
                for header in ("panHash", "ccTimestamp", "PANHash", "CCTimestamp", "ccHash", "customerPanDigest")
            ),
            ("a.csv", f"id,panamaHash\n1,{_CARD}\n", {}),
            ("a.csv", f"id,accountHash\n1,{_CARD}\n", {}),
            # A header cell that holds ";", "|" or a tab shows a table split on that delimiter, as in a European .csv
            # with commas in a name: it is no timestamp or digest label, so it hides nothing.
            *(
                ("a.csv", f"Last, First{d}Timestamp{d}{label}\nRoe, Jane{d}1700000000{d}{value}\n", {value: 2})
                for d in (";", "|", "\t")
                for label, value in (("Account", _CARD), ("Phone", "+14155550123"))
            ),
            ("a.txt", f"Last, First;Timestamp;Account\nRoe, Jane;1700000000;{_CARD}\n", {_CARD: 2}),
            # In a .tsv a comma is another delimiter too.
            *(
                ("a.tsv", f"Last\tFirst{d}Timestamp{d}Account\nRoe\tJane{d}1700000000{d}{_CARD}\n", {_CARD: 2})
                for d in (",", ";", "|")
            ),
            # Only that cell is refused: another column still counts, and a comma in a quoted cell of a .csv, or blanks
            # around the label, leave it a label.
            ("a.csv", f"x;y,timestamp\n1;2,{_TS}\n", {}),
            ("a.csv", f'id,"Timestamp, UTC"\n1,{_TS}\n', {}),
            ("a.csv", f"id, Timestamp (UTC) \n1,{_TS}\n", {}),
            ("a.tsv", f"id\tTimestamp (UTC)\n1\t{_TS}\n", {}),
            # A quoted cell that holds one of those characters is refused too, a tab in a .tsv as well as in a .csv.
            ("a.csv", f'id,"Timestamp\tUTC"\n1,{_TS}\n', {_TS: 2}),
            ("a.csv", f'id,"Timestamp;UTC"\n1,{_TS}\n', {_TS: 2}),
            ("a.tsv", f'id\t"Timestamp\tUTC"\n1\t{_TS}\n', {_TS: 2}),
            ("a.tsv", f'id\t"Timestamp|UTC"\n1\t{_TS}\n', {_TS: 2}),
            # A comma in a .tsv header cell is refused, so this timestamp is reported; the same header without the comma
            # is a label.
            ("a.tsv", f"id\tTimestamp (UTC, microseconds)\n1\t{_TS}\n", {_TS: 2}),
            ("a.tsv", f"id\tTimestamp (UTC microseconds)\n1\t{_TS}\n", {}),
            # Only those characters are recognized. A table split on another one reads as one column, whose header
            # counts only as a single word, and in a .csv as two when a name in the header holds a comma: the number
            # under the cell with the word is then not reported. In a .tsv the header is one column, so it is reported.
            ("a.csv", f"Last First:Timestamp:Account\nRoe Jane:1700000000:{_CARD}\n", {_CARD: 2}),
            ("a.csv", f"Last, First:Timestamp:Account\nRoe, Jane:1700000000:{_CARD}\n", {}),
            ("a.csv", f"Last, First Timestamp Account\nRoe, Jane 1700000000 {_CARD}\n", {}),
            ("a.tsv", f"Last, First:Timestamp:Account\nRoe, Jane:1700000000:{_CARD}\n", {_CARD: 2}),
            ("a.tsv", f"Last, First Timestamp Account\nRoe, Jane 1700000000 {_CARD}\n", {_CARD: 2}),
            # Only a cell that holds a refused character is refused: in a .csv a comma in a name of a table split on ";",
            # "|" or a tab can leave the label in a cell of its own.
            *(
                pytest.param(
                    "a.csv", f"Account{d}Name, Timestamp\nAcct{d}Roe, {_CARD}\n", {}, id=f"csv-comma-label-alone-{word}"
                )
                for d, word in ((";", "semicolon"), ("|", "pipe"), ("\t", "tab"))
            ),
            # Quoting, a byte order mark and a CRLF line end do not change the column.
            ("a.csv", f'"id","timestamp_us"\n"1","{_TS}"\n', {}),
            ("a.csv", f'name,timestamp\n"Doe, John",{_TS}\n', {}),
            ("a.csv", f"\ufefftimestamp,id\n{_TS},1\n", {}),
            ("a.csv", f"id,timestamp\r\n1,{_TS}\r\n2,{_TS}\r\n", {}),
            ("a.tsv", f"id\ttimestamp\n1\t{_TS}\n", {}),
            ("a.tsv", f"id,timestamp\n1,{_TS}\n", {_TS: 2}),
            # A tab can join four digit groups into a card-shaped candidate, but cells are separate values: in a row
            # with a column for each cell, a candidate that holds the delimiter and sits in no single cell is read
            # cell by cell, as in a .csv.
            ("a.tsv", "timestamp\tx\ty\tz\n2501\t6979\t1024\t1200\n", {}),
            ("a.tsv", "item\tbin\tqty\tprice\n2501\t6979\t1024\t1200\n", {}),
            ("a.tsv", "y1\ty2\ty3\ty4\n2019\t2020\t2020\t2021\n", {}),
            ("a.tsv", "a\tb\tc\n+1\t415\t8675309\n", {}),
            ("a.csv", "a,b,c,d\n1001,1024,1200,1100\n", {}),
            # A card or phone number in its own cell is still reported when the pattern joins it to a digit cell
            # before or after it.
            ("a.tsv", "name\tphone\tage\nJane\t+14155550123\t42\n", {"+14155550123": 2}),
            ("a.tsv", "year\tcard\n2020\t4532-0151-1283-0366\n", {"4532-0151-1283-0366": 2}),
            ("a.tsv", "card\tqty\n4532-0151-1283-0366\t4242\n", {"4532-0151-1283-0366": 2}),
            ("a.tsv", "name\ttimestamp\tage\nJane\t+14155550123\t42\n", {}),
            # What the cells hold is read, not the number the pattern made of the end of one cell and the next, and a
            # card in the cell after two joined ones is found.
            ("a.tsv", "n\tcard\n2020\t4111-1111-1111-1111 4111 1111 1111 1111\n", {}),
            ("a.tsv", "a\tb\tc\n1283 0366\t4111-1111-1111-1111\t4532 0151 1283 0366\n", {"4532 0151 1283 0366": 2}),
            # A card in one cell is reported, also with tabs in a quoted cell.
            ("a.tsv", f"id\tcard\n1\t{_CARD}\n", {_CARD: 2}),
            ("a.tsv", 'id\tnote\n1\t"4532\t0151\t1283\t0366"\n', {"4532\t0151\t1283\t0366": 2}),
            # A row that is not attributed to columns (another width, a row after a blank record) and a text file are
            # read as one line, so a match that spans cells is reported.
            ("a.tsv", "a\tb\n2501\t6979\t1024\t1200\n", {"2501\t6979\t1024\t1200": 2}),
            ("a.tsv", 'id\tnote\tx\n1\t"4532\t0151\t1283\t0366"\n', {"4532\t0151\t1283\t0366": 2}),
            ("a.tsv", 'id\tnote\n1\tx\n\n2\t"4532\t0151\t1283\t0366"\n', {"4532\t0151\t1283\t0366": 4}),
            ("a.txt", "item\tbin\tqty\tprice\n2501\t6979\t1024\t1200\n", {"2501\t6979\t1024\t1200": 2}),
            # A file that reads as one column may be a table in another delimiter: its header counts only as one word.
            ("a.csv", f"name account unix time\nJane {_CARD} 1700000000\n", {_CARD: 2}),
            ("a.csv", "name phone timestamp\nJane 415-867-5309 1700000000\n", {"415-867-5309": 2}),
            ("a.csv", f"timestamp\n{_TS}\n", {}),
            ("a.csv", f"\ttimestamp\t\n{_TS}\n", {}),
            # A blank record ends the table, so a later table is not judged by the first header.
            ("a.csv", f"id,timestamp\n1,{_TS}\n\nname,card_number\nJane,{_CARD}\n", {_CARD: 5}),
            ("a.csv", f"id,timestamp\r\n1,{_TS}\r\n\r\nname,card_number\r\nJane,{_CARD}\r\n", {_CARD: 5}),
            ("a.csv", f"id,timestamp\n1,{_TS}\n,\nname,card_number\nJane,{_CARD}\n", {_CARD: 5}),
            ("a.csv", f"id,timestamp\n1,{_TS}\n   \nname,card_number\nJane,{_CARD}\n", {_CARD: 5}),
            # After the blank record no column approves a value, but a row of the header's width is still read cell by
            # cell: a phrase excepts only its own cell, and four digit cells are four values.
            (
                "a.csv",
                "name,email,url\nJane,j1@acme-corp.io,https://acme.io/jane\n\nSam,s1@acme-corp.io,https://acme.io/sam\n",
                {"j1@acme-corp.io": 2, "s1@acme-corp.io": 4},
            ),
            ("a.tsv", "item\tbin\tqty\tprice\n1\t2\t3\t4\n\n2501\t6979\t1024\t1200\n", {}),
            ("a.csv", f"id,timestamp\n1,{_TS}\n\n2,{_TS}\n", {_TS: 4}),
            # A phone number has at least 7 digits and a country calling code, which never starts with 0.
            ("a.csv", "metric,delta\nm1,+0.37415928\nm2,+3477\nm3,+1.2345\nm4,+683 400\n", {}),
            ("a.csv", "name,phone\nJane,+683 4002\nSam,+6834002\n", {"+683 4002": 2, "+6834002": 3}),
            ("a.csv", "name,phone\nJane,+14155550123\n", {"+14155550123": 2}),
            ("a.csv", "name,phone\nJane,+44.2079460958\n", {"+44.2079460958": 2}),
            ("a.txt", "downloads +49.53% (+10-32%), U+2014, +1700 tokens, -mmin +1440, +0530\n", {}),
            # Only the digits of the match count, not those of a value after it.
            ("a.txt", "Release delta +1700 (100% increase), U+2014 (8212 decimal)\n", {}),
            ("a.txt", "Fax +683 4002 (100% free)\n+33 6 12 34 56 78\n", {"+683 4002": 1, "+33 6 12 34": 2}),
            ("a.txt", "up +1700 tokens, call +1 (415) 555-2671\n", {"+1 (415) 555-2671": 1}),
            # A trunk prefix, a long area code, a "/" or a spaced "-" does not end the number before its seventh digit.
            (
                "a.txt",
                "+33 (0)6 12 34 56 78\n+46-(0)8-12 34 56\n+33 (0)1.23.45.67.89\n+7 (48439) 2-14-56\n",
                {"+33 (0)6 12 34": 1, "+46-(0)8-12 34": 2, "+33 (0)1.23.45": 3, "+7 (48439) 2-14": 4},
            ),
            (
                "a.txt",
                "+49 30/1234567\n+49 (0)30/12345678\n+49 30 / 1234567\n+49 30 - 1234567\n",
                {"+49 30/1234567": 1, "+49 (0)30/12345678": 2, "+49 30 / 1234567": 3, "+49 30 - 1234567": 4},
            ),
            ("a.txt", "U+2028/2029, +2024/12/17, +1700/2000 tokens, +2000 - 1500, +10/100/1000 Mbps\n", {}),
            # With no separator after the country code, that form is the same as U+2028/2029, as the docs say.
            ("a.txt", "Tel.: +4930/1234567, +4930 - 1234567\n", {}),
            # A row is judged only when its columns are certain: width, header position and spanning records.
            ("a.csv", f"id,timestamp\n1,{_TS},x\n", {_TS: 2}),
            ("a.csv", f"id,timestamp\n{_TS}\n", {_TS: 2}),
            ("a.csv", f"timestamp,id\n{_TS}\n", {_TS: 2}),
            ("a.csv", f"exported on 2024-01-15\nid,timestamp\n1,{_TS}\n", {_TS: 3}),
            ("a.csv", f'id,timestamp\n1,"{_TS}\nmore"\n', {_TS: 2}),
            ("a.csv", f'id,note,timestamp\n1,"a\nb",{_TS}\n', {_TS: 3}),
            ("a.csv", f'timestamp,note\n5,"p\n{_TS},r"\n', {_TS: 3}),
            ("a.csv", f'"timestamp\n",id\n{_TS},5\n', {_TS: 3}),
            ("a.csv", f'"a\nb",x\ntimestamp,id\n{_TS},5\n', {_TS: 4}),
            ("a.csv", f'id,timestamp\n"unterminated\n1,{_TS}\n', {_TS: 3}),
            pytest.param(
                "a.csv",
                f'id,timestamp\n"{"x" * 140_000}\n1,{_TS}\n',
                {_TS: 3},
                id="quote-runs-past-the-csv-field-limit",
            ),
            # A phrase that excepts a value in text (a URL, a copyright notice, "example") excepts it in a row only
            # when it is in the field that holds the value; a row that is not attributed keeps the whole-line check.
            ("a.csv", "name,email,url\nJane,j1@acme-corp.io,https://acme.io/jane\n", {"j1@acme-corp.io": 2}),
            ("a.csv", "name,email,notes\nJane,j1@acme-corp.io,Copyright 2024 Acme\n", {"j1@acme-corp.io": 2}),
            ("a.csv", "name,phone,url\nJane,415-867-5309,https://acme.io/jane\n", {"415-867-5309": 2}),
            ("a.csv", f"id,card,note\n1,{_CARD},example order\n", {_CARD: 2}),
            ("a.csv", f"note,card\nexample order,{_CARD}\n", {_CARD: 2}),
            ("a.csv", f'note,card\n"example order",{_CARD}\n', {_CARD: 2}),
            ("a.csv", "a,b\nj1@acme-corp.io,https://j1@acme-corp.io\n", {"j1@acme-corp.io": 2}),
            ("a.csv", "name,url\nJane,https://j1@acme-corp.io/x\n", {}),
            ("a.csv", f"id,note\n1,example {_CARD}\n", {}),
            ("a.csv", "name,email\nJane,j1@acme-corp.io,https://acme.io/jane\n", {}),
            ("a.txt", "Jane j1@acme-corp.io https://acme.io/jane\n", {}),
            # A record is attributed to columns only up to 65,536 characters, which bounds the work on a very wide row.
            pytest.param(
                "a.csv",
                f"id,timestamp,pad\n1,{_TS},{'x' * (65_536 - len(f'1,{_TS},'))}\n",
                {},
                id="record-at-the-length-cap",
            ),
            pytest.param(
                "a.csv",
                f"id,timestamp,pad\n1,{_TS},{'x' * (65_537 - len(f'1,{_TS},'))}\n",
                {_TS: 2},
                id="record-over-the-length-cap",
            ),
        ],
    )
    def test_numbers_in_delimited_data_follow_their_column_header(self, tmp_path, name, text, reported):
        (tmp_path / name).write_bytes(text.encode("utf-8"))
        result = SecurityValidator().validate_pii_only(tmp_path)
        findings = [f for f in result.findings if f.check_name in {"credit_cards", "phone_numbers", "emails", "ssn"}]
        assert {f.metadata["matched_value"]: f.line_number for f in findings} == reported

    def test_the_reads_of_a_row_do_not_grow_with_the_numbers_on_it(self, tmp_path, monkeypatch):
        """A row must not be parsed again for each number that asks which column holds it, nor read again for each
        coordinate pair that asks whether its line has a geospatial cue."""
        parsed: list[int] = []
        cue_texts: list[int] = []
        cue_variants = SecurityValidator._cue_text_variants

        def counting_reader(lines, **kwargs):
            parsed.append(len(lines))
            return csv.reader(lines, **kwargs)

        def counting_variants(cls, text):
            cue_texts.append(len(text))
            return cue_variants(text)

        monkeypatch.setattr(base, "csv", SimpleNamespace(reader=counting_reader, Error=csv.Error))
        monkeypatch.setattr(SecurityValidator, "_cue_text_variants", classmethod(counting_variants))

        def reads_for(columns: int) -> tuple[int, int]:
            folder = tmp_path / f"wide-{columns}"
            folder.mkdir()
            numbers = ",".join(f"{n}.123456" for n in range(1, columns + 1))
            text = f"{','.join(['timestamp'] * columns)}\n{','.join([_TS] * columns)}\n{numbers}\n"
            (folder / "a.csv").write_text(text, encoding="utf-8")
            SecurityValidator._geospatial_verdicts.cache_clear()
            parsed.clear()
            cue_texts.clear()
            result = SecurityValidator().validate_pii_only(folder)
            # The decimals are coordinate-shaped but have no cue, so they are not reported.
            assert [f for f in result.findings if f.check_name in ("credit_cards", "gps_coordinates")] == []
            return len(parsed), len(cue_texts)

        narrow = reads_for(2)
        assert min(narrow) > 0
        assert reads_for(60) == narrow

        # A soft cue such as office on the row cues every pair on it, and each pair asks whether a technical label
        # came before it. The answer is carried along the row: four times the width is four times the text searched,
        # where a search of the row for each pair would be sixteen times.
        def searched_for(columns: int) -> tuple[int, int]:
            folder = tmp_path / f"office-{columns}"
            folder.mkdir()
            numbers = ",".join(f"{n % 89 + 1}.{n:06d}" for n in range(columns))
            (folder / "emb.csv").write_text(f"id,text\n1,the office,{numbers}\n", encoding="utf-8")
            SecurityValidator._geospatial_verdicts.cache_clear()
            cue_texts.clear()
            result = SecurityValidator().validate_pii_only(folder)
            assert [f.line_number for f in result.findings if f.check_name == "gps_coordinates"] == [2]
            return len(cue_texts), sum(cue_texts)

        calls, characters = searched_for(200)
        wide_calls, wide_characters = searched_for(800)
        assert wide_calls < 5 * calls
        assert wide_characters < 5 * characters

        # A cue in the file name keeps the pair.
        (tmp_path / "gps.csv").write_text("37.774929,-122.419416\n", encoding="utf-8")
        gps = SecurityValidator().validate_pii_only(tmp_path / "gps.csv")
        assert [f.line_number for f in gps.findings if f.check_name == "gps_coordinates"] == [1]

    @pytest.mark.parametrize(
        ("cases", "least_decided", "least_mixed"),
        [pytest.param(_EDGE_CASES, 30, 8, id="edge-rows"), pytest.param(_random_cases(1500), 1500, 150, id="random")],
    )
    def test_pairs_without_a_cue_are_the_ones_the_per_pair_reference_finds(self, cases, least_decided, least_mixed):
        """A row is decided once, carrying the technical labels along it, and not again for each pair."""
        decided = mixed = 0
        for line, before, expected in cases:
            context = "\n".join((*before, line))
            reference = _reference_lacking(line, context)
            pairs = list(_GPS_PAIR.finditer(line))

            assert SecurityValidator._pairs_lacking_geospatial_context(line, context, pairs) == reference, line
            assert expected in (None, reference), line
            labelled, plain = SecurityValidator._geospatial_verdicts(line, context)
            decided += len(pairs) if labelled != plain else 0
            mixed += len(set(reference)) > 1
        # The rows must reach the pairs that a technical label decides, and rows where it decides some pairs only.
        assert decided >= least_decided
        assert mixed >= least_mixed

    def test_delimited_data_is_scanned_outside_evals_and_as_a_file_target(self, tmp_path):
        for folder in ("data", "evals"):
            (tmp_path / folder).mkdir()
            (tmp_path / folder / "contacts.csv").write_text("name,email\nJane,j1@acme-corp.io\n", encoding="utf-8")
        # The extension of a delimited data file matches in any letter case, as a tool on Windows writes A.CSV.
        capitals = tmp_path / "A.CSV"
        capitals.write_text(f"id,timestamp,email\n1,{_TS},j9@acme-corp.io\n", encoding="utf-8")
        mixed = tmp_path / "contacts.CsV"
        mixed.write_text("name,email\nJane,j2@acme-corp.io\n", encoding="utf-8")
        # The other extensions still match in lower case only.
        (tmp_path / "A.TXT").write_text("Jane j3@acme-corp.io\n", encoding="utf-8")

        folder_run = SecurityValidator().validate_pii_only(tmp_path)
        file_run = SecurityValidator().validate_pii_only(tmp_path / "data" / "contacts.csv")

        assert {(f.file_path, f.line_number) for f in _email_findings(folder_run)} == {
            ("data/contacts.csv", 2),
            ("A.CSV", 2),
            ("contacts.CsV", 2),
        }
        assert {(f.metadata["matched_value"], f.line_number) for f in _email_findings(file_run)} == {
            ("j1@acme-corp.io", 2)
        }
        for target, value in ((mixed, "j2@acme-corp.io"), (capitals, "j9@acme-corp.io")):
            findings = SecurityValidator().validate_pii_only(target).findings
            # The timestamp column of A.CSV is judged by its header, as in a file named a.csv.
            assert [f.metadata["matched_value"] for f in findings if f.check_name in ("credit_cards", "emails")] == [
                value
            ]

    def test_minified_bundle_with_version_like_numbers_finishes(self, tmp_path):
        bundle = tmp_path / "bundle.js"
        bundle.write_text('d="M20.499v' + ".001.021.003.021" * 1600 + '";\n', encoding="utf-8")
        script = """
import json
import sys
from pathlib import Path
from skillevaluator.validators.security import SecurityValidator
result = SecurityValidator().validate_pii_only(Path(sys.argv[1]))
print(json.dumps([finding.check_name for finding in result.findings]))
"""
        # A subprocess keeps a stall from hanging pytest.
        completed = subprocess.run(
            [sys.executable, "-c", script, str(bundle)], capture_output=True, text=True, timeout=120, check=True
        )

        assert json.loads(completed.stdout) == ["ip_addresses"]

    def test_repeated_value_collapses_to_one_finding(self, skill_with_repeated_emails):
        result = SecurityValidator().validate_pii_only(skill_with_repeated_emails)

        findings = _email_findings(result)
        by_value = {f.metadata.get("matched_value"): f for f in findings}
        assert set(by_value) == {"boss@company.com", "alice@company.com"}

        boss = by_value["boss@company.com"]
        assert boss.metadata["occurrence_count"] == 3
        assert [o["line"] for o in boss.metadata["occurrences"]] == [2, 3, 5]
        assert "boss@company.com" in boss.message
        assert "3 occurrences" in boss.message
        assert "workflows/guide.md" in boss.message
        assert boss.line_number == 2

    def test_single_occurrence_message_names_the_value(self, skill_with_repeated_emails):
        result = SecurityValidator().validate_pii_only(skill_with_repeated_emails)

        alice = {f.metadata.get("matched_value"): f for f in _email_findings(result)}["alice@company.com"]
        assert alice.metadata["occurrence_count"] == 1
        assert "alice@company.com" in alice.message
        assert "occurrences" not in alice.message

    def test_error_count_matches_unique_values(self, skill_with_repeated_emails):
        result = SecurityValidator().validate_pii_only(skill_with_repeated_emails)

        email_errors = [e for e in result.errors if "email" in e.lower()]
        assert len(email_errors) == 2

    def test_groups_span_files(self, skill_with_repeated_emails):
        (skill_with_repeated_emails / "workflows" / "extra.md").write_text("Also ping boss@company.com here.\n")

        result = SecurityValidator().validate_pii_only(skill_with_repeated_emails)

        boss = {f.metadata.get("matched_value"): f for f in _email_findings(result)}["boss@company.com"]
        assert boss.metadata["occurrence_count"] == 4
        files = {o["file"] for o in boss.metadata["occurrences"]}
        assert files == {"workflows/guide.md", "workflows/extra.md"}
        assert "workflows/extra.md" in boss.message

    def test_distinct_values_stay_separate(self, tmp_path):
        skill = tmp_path / "two-skill"
        skill.mkdir()
        (skill / "SKILL.md").write_text("---\nname: two-skill\ndescription: two addresses\n---\n")
        (skill / "notes.md").write_text("Ping bob@company.com then carol@company.com.\n")

        result = SecurityValidator().validate_pii_only(skill)

        values = {f.metadata.get("matched_value") for f in _email_findings(result)}
        # regex reports the first match per line; a second value on another line groups separately
        (skill / "notes2.md").write_text("Direct line to carol@company.com.\n")
        result = SecurityValidator().validate_pii_only(skill)
        values = {f.metadata.get("matched_value") for f in _email_findings(result)}
        assert values == {"bob@company.com", "carol@company.com"}


def test_folder_run_counts_folded_locations_once(tmp_path):
    from skillevaluator.models.result import ValidationResult
    from skillevaluator.reporting.finding_summary import summarize_findings

    skill = tmp_path / "support"
    skill.mkdir()
    (skill / "SKILL.md").write_text(
        "---\nname: support\ndescription: support helper\n---\nMail boss@company.com now.\nCC boss@company.com too.\n"
    )
    single = SecurityValidator(use_llm=False).validate_pii_only(skill)
    parent = ValidationResult()
    parent.merge_with_prefix(single, "support")

    [finding] = [f for f in parent.findings if f.check_name == "emails"]
    assert {item["file"] for item in finding.metadata["occurrences"]} == {finding.file_path}
    summary = summarize_findings([parent])
    assert summary["distinct_occurrences"] == summarize_findings([single])["distinct_occurrences"]
