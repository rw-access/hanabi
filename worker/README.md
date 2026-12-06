# Hanabi online

The public board offers solo on your device and invite-only games for two people. **Play solo** downloads the Balance recurrent model when the first deal starts. The browser saves the latest solo deal and the model's memory after each turn. Once the board and model have been cached, **Resume solo** and refresh also work offline. Casual avoids uncertain plays with one fuse left, and Competitive uses the model's own move selection. New hosted solo rooms use Balance through the same two play styles. Existing hosted solo rooms keep their original partner.

Create a room and send the link or eight-character code to a teammate. Opening the link previews the invite. **Join room** claims the second seat. Reloading in the same browser restores your seat. An idle room expires after 24 hours.

## Local development

Use Node.js 22.18+ and Python with pip. The Worker uses Pyodide's Python 3.14 NumPy wheel. Run these commands from the project root.

```sh
npm ci
python3 -m pip install --target python_modules --no-deps --no-compile --require-hashes -r worker/requirements.txt
python3 -m pip install --target python_modules --no-deps --no-compile --only-binary=:all: \
  --platform pyemscripten_2026_0_wasm32 --python-version 3.14 --implementation cp --abi cp314 \
  --require-hashes -r worker/requirements-wasm.txt
npm run dev:worker
```

Open `http://localhost:8787/play/hanabi/`. To try both seats on one device, use separate browser profiles. Run `npm run build` after editing a runtime module or board asset to refresh the files watched by Wrangler.

## Verification

```sh
python3 -m unittest discover
python3 -m tests.online_runtime http://localhost:8787/play/hanabi/
npx playwright install chromium
npm run test:online
node --test tests/solo-engine.test.mjs tests/solo-policy.mjs
npm run check:worker
```

The runtime test creates disposable rooms. Pass `--pause-for-restart` to stop at the first move, restart Wrangler with the same local storage, and verify recovery. The browser test uses separate desktop and mobile contexts. Set `HANABI_URL` to the running board and `CHROMIUM_EXECUTABLE` to use an existing Chromium installation.

## Deployment and recovery

`wrangler.jsonc` defines the Hanabi Worker, static assets, and one SQLite-backed Durable Object per room. The build stages the public files under `dist/assets/play/hanabi/` and selects the Python modules needed for gameplay. The room stores a private draw order and accepted actions. Browsers receive only their seat’s view. WebSockets notify connected players when to fetch it.

Authenticate Wrangler for the target account, check the four configured routes, run `npm run check:worker`, then `npm run deploy:worker`. Verify the public board, `/play/hanabi/api/health`, an invite and a move from each seat before linking the game in the catalog.

The build checks the Balance checkpoint and browser binary against the benchmark receipt. Saved solo deals track the revision of the computer's memory. If the on-device model changes, the browser rebuilds that memory by replaying its seat's past observations and preserves the saved table.

To withdraw the first release, remove its catalog link and four Hanabi routes. Keep the room namespace so existing games remain recoverable through their idle window. For later releases, check stored room format compatibility before restoring the previous Worker version.
