import { execFileSync } from 'node:child_process'
import { mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import assert from 'node:assert/strict'

const [repositoryArg, stageArg, pythonArg] = process.argv.slice(2)
const fixture = path.dirname(fileURLToPath(import.meta.url))
const repository = realpathSync(repositoryArg)
const stage = realpathSync(stageArg)
const python = path.resolve(pythonArg)  // Preserve the virtualenv launcher.
const desktop = path.join(repository, 'apps', 'desktop')
const require = createRequire(path.join(desktop, 'package.json'))
const { _electron, expect } = require('@playwright/test')
const skill = 'example-skill'
assert.equal(process.platform, 'darwin', 'this check needs the hosted macOS GUI')
assert.equal(process.env.GITHUB_ACTIONS, 'true', 'this fixture is scoped to the disposable GitHub runner')

const home = path.join(stage, 'home')
const userData = path.join(stage, 'user-data')
const temp = path.join(stage, 'tmp')
const bin = path.join(stage, 'bin')
const pythonInvoker = path.join(bin, 'candidate-python')
const backendProof = path.join(stage, 'backend-starts')
const appData = path.join(stage, 'app-data')
const sessionData = path.join(stage, 'session-data')
const electronPaths = { home, appData, userData, sessionData, temp }
for (const directory of [...Object.values(electronPaths), bin]) mkdirSync(directory, { recursive: true })

// Hermes reads userData during module evaluation. Electron's native loader
// applies this preload before it loads the candidate's unchanged package.
const bootstrap = path.join(stage, 'scratch-paths.cjs')
writeFileSync(bootstrap, `const { app } = require('electron/main')
for (const [name, directory] of Object.entries(${JSON.stringify(electronPaths)})) {
  app.setPath(name, directory)
}
app.on('render-process-gone', (_event, _contents, { reason, exitCode }) => {
  console.error('[fixture] renderer exit:', reason, exitCode)
})
app.on('child-process-gone', (_event, { type, reason, exitCode }) => {
  console.error('[fixture] child exit:', type, reason, exitCode)
})
`)

function writeJson(name, value) {
  writeFileSync(path.join(userData, name), JSON.stringify(value))
}
writeJson('quick-entry.json', { enabled: false })
writeJson('window-state.json', { x: 0, y: 0, width: 1100, height: 770, isMaximized: false })
writeJson('zoom-state.json', { zoomLevel: 0 })
writeFileSync(path.join(bin, 'gh'), '#!/bin/sh\nexit 1\n', { mode: 0o700 })

// Probe the real child using the same interpreter and environment, then
// exec unchanged. Desktop intentionally uses a separate workspace cwd.
writeFileSync(pythonInvoker, `#!/bin/sh
set -eu
for arg do
  if [ "$arg" = serve ]; then
    [ "$#" -ge 2 ] && [ "$1" = -m ] && [ "$2" = hermes_cli.main ] || exit 65
    "$GAP551_REAL_PYTHON" -B -c 'import importlib.util; spec = importlib.util.find_spec("hermes_cli"); assert spec and spec.origin; print(spec.origin)' >> "$GAP551_BACKEND_PROOF"
    break
  fi
done
exec "$GAP551_REAL_PYTHON" "$@"
`, { mode: 0o700 })

const env = {
  PATH: `${bin}:${path.dirname(python)}:/usr/bin:/bin:/usr/sbin:/sbin`,
  HOME: home, USERPROFILE: home, TMPDIR: temp, MAC_CHROMIUM_TMPDIR: temp, LANG: 'en_US.UTF-8', LC_ALL: 'en_US.UTF-8',
  HERMES_HOME: path.join(home, '.hermes'),
  HERMES_DESKTOP_HERMES_ROOT: repository,
  HERMES_DESKTOP_PYTHON: pythonInvoker,
  HERMES_DESKTOP_USER_DATA_DIR: userData,
  HERMES_DESKTOP_TMPDIR: temp,
  HERMES_DESKTOP_APP_NAME: 'HermesGAP551Fixture',
  HERMES_DESKTOP_SKIP_PROTOCOL_REGISTRATION: '1',
  HERMES_DESKTOP_SKIP_QUIT_CONFIRM: '1',
  HERMES_DESKTOP_IGNORE_EXISTING: '1',
  HERMES_DESKTOP_CDP_PORT: 'off',
  HERMES_DISABLE_LAZY_INSTALLS: '1',
  GIT_NO_LAZY_FETCH: '1',
  PYTHONNOUSERSITE: '1',
  PYTHONPATH: repository,
  PYTHONDONTWRITEBYTECODE: '1',
  GAP551_BACKEND_PROOF: backendProof,
  GAP551_REAL_PYTHON: python,
  MOCK_API_KEY: 'synthetic-fixture-value',
}

function invokeFixture(...args) {
  return execFileSync(python, ['-B', path.join(fixture, 'profile_fixture.py'), ...args], {
    cwd: repository, env, encoding: 'utf8', timeout: 30_000,
  })
}
invokeFixture('seed')

function observe(profile) {
  return JSON.parse(invokeFixture('observe', profile))
}
function expected(enabled, disabled) {
  return { disabled, discovered: enabled, fullView: enabled, disabledRefusal: !enabled }
}
const fixtureBeta = expected(true, [])
const betaFile = path.join(env.HERMES_HOME, 'profiles', 'beta', 'config.yaml')

const electron = require('electron')
const app = await _electron.launch({
  executablePath: electron,
  // Match Hermes' own Core E2E launch flags. The disposable environment
  // still runs inside the independently tested outer host sandbox.
  args: ['--require', bootstrap, '--lang=en-US', '--mute-audio', '--disable-gpu', '--no-sandbox', desktop],
  env,
  cwd: desktop,
  timeout: 60_000,
})
try {
  const page = await app.firstWindow({ timeout: 90_000 })
  // Chromium is muted at process start. Pin every webContents mute before
  // interaction, and reject a different or packaged Electron under test.
  const isolation = await app.evaluate(({ app, BrowserWindow }) => {
    const windows = BrowserWindow.getAllWindows()
    for (const window of windows) window.webContents.setAudioMuted(true)
    return {
      muteSwitch: app.commandLine.hasSwitch('mute-audio'),
      packaged: app.isPackaged,
      userData: app.getPath('userData'),
      sessionData: app.getPath('sessionData'),
      appPath: app.getAppPath(),
      windows: windows.length,
      mutedWindows: windows.filter(window => window.webContents.isAudioMuted()).length,
    }
  })
  assert.equal(isolation.muteSwitch, true)
  assert.equal(isolation.packaged, false)
  assert.equal(realpathSync(isolation.userData), userData)
  assert.equal(realpathSync(isolation.sessionData), sessionData)
  assert.equal(realpathSync(isolation.appPath), desktop)
  assert.ok(isolation.windows > 0 && isolation.mutedWindows === isolation.windows)

  const bots = page.getByRole('button', { name: 'Bots', exact: true })
    .or(page.getByRole('tab', { name: 'Bots', exact: true })).first()
  await bots.click({ timeout: 90_000 })
  const roster = page.locator('[data-slot="bots-roster"]')
  for (const name of ['alpha', 'beta']) {
    await expect(roster.locator(`[data-roster-key="local::${name}"]`)).toBeVisible({ timeout: 60_000 })
  }
  const candidatePackage = realpathSync(path.join(repository, 'hermes_cli', '__init__.py'))
  const backendOrigins = readFileSync(backendProof, 'utf8').trim().split('\n').filter(Boolean)
  assert.ok(backendOrigins.length > 0 && backendOrigins.every(origin => realpathSync(origin) === candidatePackage),
    'Desktop did not exec real hermes serve with the candidate import root')
  const betaBefore = readFileSync(betaFile)

  async function openEditor(profile) {
    await roster.locator(`[data-roster-key="local::${profile}"]`).click({ button: 'right' })
    await page.getByRole('menuitem', { name: 'Edit…', exact: true }).click()
    const dialog = page.getByRole('dialog', { name: 'Edit profile' })
    await dialog.getByRole('button', { name: /^Advanced — model, skills/ }).click()
    const checkbox = dialog.getByRole('checkbox', { name: skill, exact: true })
    const toggle = dialog.getByRole('switch', { name: skill, exact: true })
    const control = checkbox.or(toggle)
    await expect(control).toBeVisible({ timeout: 60_000 })
    return { dialog, control, staged: (await checkbox.count()) === 1 }
  }

  async function readOrToggle(profile, knownState, wantedState) {
    const { dialog, control, staged } = await openEditor(profile)
    if (knownState) await expect(control).toBeChecked()
    else await expect(control).not.toBeChecked()
    if (wantedState !== undefined) {
      await control.click()
      if (wantedState) await expect(control).toBeChecked()
      else await expect(control).not.toBeChecked()
    }
    await dialog.getByRole('button', {
      name: staged && wantedState !== undefined ? 'Save' : 'Cancel',
      exact: true,
    }).click()
    await expect(dialog).not.toBeVisible()
  }

  await readOrToggle('beta', true)
  assert.deepEqual(observe('beta'), fixtureBeta)
  await readOrToggle('alpha', false)
  assert.deepEqual(observe('alpha'), expected(false, ['Example-Skill']))
  console.log('PASS initial Alpha checkbox, preserved mixed-case YAML, discovery and full-view refusal')

  await readOrToggle('alpha', false, true)
  await expect.poll(() => observe('alpha'), { timeout: 30_000 }).toEqual(expected(true, []))
  await readOrToggle('alpha', true)
  console.log('PASS Alpha enable persisted and fresh discovery plus full-view agree')

  await readOrToggle('alpha', true, false)
  await expect.poll(() => observe('alpha'), { timeout: 30_000 }).toEqual(expected(false, [skill]))
  await readOrToggle('alpha', false)
  console.log('PASS Alpha disable persisted and fresh discovery plus full-view agree')

  await readOrToggle('beta', true)
  assert.deepEqual(observe('beta'), fixtureBeta)
  assert.deepEqual(readFileSync(betaFile), betaBefore)
  console.log('PASS Beta checkbox, YAML bytes, discovery and full view stayed unchanged')
} finally {
  await app.close()
}
