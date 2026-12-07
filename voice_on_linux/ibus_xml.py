"""IBus component XML renderer, atomic writer, and validator."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

PLACEHOLDER = "@EXEC_COMMAND@"
ALT_PLACEHOLDER = "{{EXEC_COMMAND}}"
DEFAULT_TEMPLATE_PATH = (
    Path(__file__).resolve().parent.parent / "ibus" / "voice-tr.xml.in"
)

_FALLBACK_TEMPLATE = """<?xml version="1.0" encoding="utf-8"?>
<component>
    <name>org.freedesktop.IBus.VoiceTr</name>
    <description>Türkçe Sesle Yazma (FastConformer RNN-T)</description>
    <exec>@EXEC_COMMAND@</exec>
    <version>0.1.0</version>
    <author>mur-labs</author>
    <license>MIT</license>
    <homepage>https://github.com/mur-labs/Voice_On_Linux</homepage>
    <textdomain>ibus-voice-tr</textdomain>
    <engines>
        <engine>
            <name>voice-tr</name>
            <language>tr</language>
            <license>MIT</license>
            <author>mur-labs</author>
            <layout>tr</layout>
            <longname>Türkçe (Sesle Yazma)</longname>
            <description>Gboard tarzı gerçek zamanlı FastConformer sesle yazma (F9)</description>
            <rank>90</rank>
            <symbol>🎤</symbol>
            <icon>audio-input-microphone</icon>
        </engine>
    </engines>
</component>
"""

_XML_ESCAPE_ENTITIES = {
    '"': "&quot;",
    "'": "&apos;",
}


def _normalize_exec_path(exec_path: str | os.PathLike[str]) -> str:
    try:
        raw = os.fspath(exec_path)
    except TypeError as exc:
        raise ValueError("exec_path must be a non-empty string or PathLike") from exc

    if not isinstance(raw, str):
        raise ValueError("exec_path must resolve to a string")
    if "\x00" in raw:
        raise ValueError("exec_path must not contain NUL bytes")
    if not raw.strip():
        raise ValueError("exec_path must not be empty")
    return raw


def _load_template(template_path: Path | str | None = None) -> str:
    if template_path is not None:
        return Path(template_path).read_text(encoding="utf-8")
    if DEFAULT_TEMPLATE_PATH.is_file():
        return DEFAULT_TEMPLATE_PATH.read_text(encoding="utf-8")
    return _FALLBACK_TEMPLATE


def render_component_xml(
    exec_path: str | os.PathLike[str],
    template_path: Path | str | None = None,
) -> str:
    """Render an IBus component XML string with an XML-escaped `<exec>` command."""
    exec_str = _normalize_exec_path(exec_path)
    template = _load_template(template_path=template_path)

    escaped_exec = xml_escape(exec_str, _XML_ESCAPE_ENTITIES)
    if PLACEHOLDER in template:
        rendered = template.replace(PLACEHOLDER, escaped_exec)
    elif ALT_PLACEHOLDER in template:
        rendered = template.replace(ALT_PLACEHOLDER, escaped_exec)
    else:
        raise ValueError(
            f"Template does not contain {PLACEHOLDER!r} or {ALT_PLACEHOLDER!r}"
        )

    ET.fromstring(rendered)
    return rendered


def write_component_xml(
    output_path: Path | str,
    exec_path: str | os.PathLike[str],
    template_path: Path | str | None = None,
) -> Path:
    """Atomically write the rendered IBus component XML to `output_path`."""
    rendered = render_component_xml(exec_path, template_path=template_path)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return target


def validate_component_xml(
    xml_path: Path | str,
    *,
    check_ibus: bool = True,
) -> bool:
    """Validate XML structure and (when available) GI `IBus.Component` parsing."""
    path = Path(xml_path)
    if not path.is_file():
        return False

    try:
        text = path.read_text(encoding="utf-8")
        root = ET.fromstring(text)
    except (OSError, UnicodeDecodeError, ET.ParseError):
        return False

    if root.tag != "component":
        return False
    if not (root.findtext("name") or "").strip():
        return False
    if not (root.findtext("exec") or "").strip():
        return False

    engines = root.findall("./engines/engine")
    if not engines:
        return False
    for eng in engines:
        if not (eng.findtext("name") or "").strip():
            return False
        if not (eng.findtext("language") or "").strip():
            return False

    if not check_ibus:
        return True

    try:
        import gi

        gi.require_version("IBus", "1.0")
        from gi.repository import GLib, IBus
    except (ImportError, ValueError):
        return True

    try:
        comp = IBus.Component.new_from_file(str(path))
    except (TypeError, ValueError, GLib.Error):
        return False

    if comp is None:
        return False
    if not (comp.get_name() or "").strip():
        return False
    if not (comp.get_exec() or "").strip():
        return False
    if len(comp.get_engines()) < 1:
        return False
    return True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice_on_linux.ibus_xml",
        description="Render, write, and validate the Voice On Linux IBus component XML.",
    )
    parser.add_argument(
        "--exec-path",
        default=None,
        help="Command placed inside the component <exec> element.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Destination path for the generated voice-tr.xml file.",
    )
    parser.add_argument(
        "-t",
        "--template",
        type=Path,
        default=None,
        help="Optional path to an alternative voice-tr.xml.in template.",
    )
    parser.add_argument(
        "--validate",
        nargs="?",
        const=True,
        default=False,
        help="Validate the output XML (or a standalone XML path if given).",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Suppress informational status messages.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for rendering, writing, and validating `voice-tr.xml`."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if isinstance(args.validate, str) and args.exec_path is None and args.output is None:
        target = Path(args.validate)
        ok = validate_component_xml(target)
        if not ok:
            print(f"Error: invalid IBus component XML: {target}", file=sys.stderr)
            return 1
        if not args.quiet:
            print(f"OK: {target}")
        return 0

    if args.validate is True and args.exec_path is None:
        if args.output is None:
            print(
                "Error: --validate requires either a file path or --output.",
                file=sys.stderr,
            )
            return 1
        ok = validate_component_xml(args.output)
        if not ok:
            print(f"Error: invalid IBus component XML: {args.output}", file=sys.stderr)
            return 1
        if not args.quiet:
            print(f"OK: {args.output}")
        return 0

    if args.exec_path is None:
        parser.error("--exec-path is required unless validating an existing XML file")

    try:
        if args.output is not None:
            written = write_component_xml(
                args.output,
                args.exec_path,
                template_path=args.template,
            )
            if args.validate and not validate_component_xml(written):
                print(
                    f"Error: generated XML failed validation: {written}",
                    file=sys.stderr,
                )
                return 1
            if not args.quiet:
                print(f"Wrote {written}")
            return 0

        rendered = render_component_xml(args.exec_path, template_path=args.template)
        sys.stdout.write(rendered)
        if not rendered.endswith("\n"):
            sys.stdout.write("\n")
        return 0
    except (OSError, ValueError, ET.ParseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
