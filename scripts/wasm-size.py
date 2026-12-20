#!/usr/bin/env python3
"""Trunk's post-build hook (Trunk.toml): writes the shipped module's size into
the page's loader. Trunk 0.22 hands its initializer the module's size as
wasm-bindgen left it, before wasm-opt shrinks it by a third, so the page's
download progress (startup-initializer.mjs) would end at two thirds and
jump. Pages without the initializer are left as they are."""
import os
import re
import sys

staging = os.environ.get("TRUNK_STAGING_DIR")
if not staging:
    sys.exit("TRUNK_STAGING_DIR is not set: this runs as Trunk's post_build hook")
page_path = os.path.join(staging, "index.html")
with open(page_path, encoding="utf-8") as file:
    page = file.read()
call = re.compile(r"(__trunkInitializer\(init, '([^']*_bg\.wasm)', )(\d+)(,)")
match = call.search(page)
if not match:
    if "__trunkInitializer(init, " in page and "initializer from" in page:
        sys.exit("the page's Trunk loader has an initializer but no size this hook can read")
    sys.exit(0)
module = os.path.join(staging, os.path.basename(match.group(2)))
size = os.path.getsize(module)
page = call.sub(lambda m: f"{m.group(1)}{size}{m.group(4)}", page, count=1)
with open(page_path, "w", encoding="utf-8") as file:
    file.write(page)
print(f"wasm-size: {os.path.basename(module)} is {size} bytes, written into the page")
