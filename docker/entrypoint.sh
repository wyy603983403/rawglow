#!/bin/sh
# Run the RawGlow CLI with the image's verified darktable install.
set -eu
record=$(find "$RAWGLOW_DARKTABLE_ROOT" -maxdepth 2 -name install.json | head -n 1)
if [ "${1:-}" = "look" ] && [ -n "$record" ]; then
    case " $* " in
        *" --darktable-install "*) ;;
        *) shift; set -- look --darktable-install "$record" "$@" ;;
    esac
fi
exec python -m rawglow "$@"
