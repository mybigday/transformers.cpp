#!/bin/sh
# Installs the packages for Node.js and the Web, as `npm run pack` made them, into a new project, and uses them there. Checks the types of all.
set -e
root=$(cd "$(dirname "$0")/.." && pwd)
project=$(mktemp -d)
trap 'rm -rf "$project"' EXIT
cd "$project"
echo '{ "private": true, "type": "module" }' > package.json
npm install --no-audit --no-fund --ignore-scripts "$root"/dist/npm/fugood-transformers.node-*.tgz "$root"/dist/npm/transformers.wasm-*.tgz onnxruntime-node@1.31.1 onnxruntime-web@1.31.1
# That of React Native is only for its types here.
mkdir node_modules/transformers.rn
tar -xzf "$root"/dist/npm/transformers.rn-*.tgz -C node_modules/transformers.rn --strip-components 1
cp "$root/tests/types.ts" .
"$root/node_modules/.bin/tsc" --ignoreConfig --noEmit --strict --target esnext --module nodenext --lib esnext,dom,dom.iterable types.ts
"$root/node_modules/.bin/tsc" --ignoreConfig --noEmit --strict --target esnext --module esnext --moduleResolution bundler --lib esnext,dom,dom.iterable types.ts
# All tasks have types.
sed -n 's/.*static constexpr const char \* name = "\([a-z0-9-]*\)".*/\1/p' "$root/include/transformers/tasks.h" | sort > tasks.cpp.txt
sed -n "/^export interface Tasks</,/^}/s/^  '\\{0,1\\}\\([a-z0-9-]*\\)'\\{0,1\\}: Of<.*/\\1/p" "$root/bindings/common/tasks.d.ts" | sort > tasks.ts.txt
diff tasks.cpp.txt tasks.ts.txt
cat > use.js <<'END'
import { AutoCache, createRuntime, DynamicCache, StaticCache } from '@fugood/transformers.node'
import { createRuntime as web } from 'transformers.wasm'
if (!(await createRuntime()).version || [new AutoCache(), new DynamicCache(), new StaticCache()].some((cache) => cache.length !== 0) || typeof web !== 'function') throw new Error('not usable')
END
node use.js
TFCPP_TEST_PACKAGE="$project/node_modules/@fugood/transformers.node" node --test "$root/tests/node/test.mjs"
cat > page.js <<'END'
import * as ort from 'onnxruntime-web'
import { createRuntime } from 'transformers.wasm'
createRuntime({ ort })
END
echo '<script type="module" src="./page.js"></script>' > index.html
npx --yes vite@7 build --logLevel warn
ls dist/assets | grep 'tfcpp.jspi.*wasm' && ls dist/assets | grep 'tfcpp.asyncify.*wasm' # the bundler found them
