/* Screenshot every page of the React site at three widths and report anything
   that overflows horizontally.
 *
 *   cd web && node scripts/screenshot_pages.mjs            # against the dev server
 *   cd web && node scripts/screenshot_pages.mjs --base http://127.0.0.1:4173
 *   cd web && node scripts/screenshot_pages.mjs --channel msedge
 *
 * Writes to web/screenshots/<width>/<page>.png, which .gitignore excludes: the
 * images are for looking at, not for committing. The exit status is non-zero if
 * any page is wider than its viewport, which is the bug this catches - a single
 * unwrapped table or a fixed width makes the whole page scroll sideways on a
 * phone, and every page then looks broken.
 */
import { chromium } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';

const args = process.argv.slice(2);

/* indexOf returns -1 for a flag that is absent, and args[-1 + 1] is args[0],
   which is the NEXT flag: --base once arrived as the browser channel. */
function flag(name, fallback) {
  const at = args.indexOf(name);
  return at === -1 ? fallback : (args[at + 1] ?? fallback);
}

const base = flag('--base', 'http://127.0.0.1:5173').replace(/\/$/, '');
/* Next to the script's own package, so it does not matter where it is run from. */
const outRoot = path.resolve(import.meta.dirname, '..', 'screenshots');

const PAGES = ['/', '/forecast', '/predict', '/timeline', '/models', '/compare',
               '/explore/overview', '/datasets', '/genes', '/library', '/assistant',
               '/about'];

const SIZES = [
  { name: 'mobile-360', width: 360, height: 740, mobile: true },
  { name: 'tablet-768', width: 768, height: 1024, mobile: true },
  { name: 'desktop-1280', width: 1280, height: 900, mobile: false },
];

/* Use a browser already on the machine (--channel chrome|msedge) rather than
   Playwright's own download, which this network could not finish. Pass
   --download to use the bundled one once `npx playwright install` has run. */
const channel = args.includes('--download') ? undefined : flag('--channel', 'chrome');
const browser = await chromium.launch(channel ? { channel } : {});
let problems = 0;

for (const size of SIZES) {
  const dir = path.join(outRoot, size.name);
  await mkdir(dir, { recursive: true });
  const context = await browser.newContext({
    viewport: { width: size.width, height: size.height },
    deviceScaleFactor: 1,
    isMobile: size.mobile,
    hasTouch: size.mobile,
  });
  const page = await context.newPage();

  const consoleErrors = [];
  page.on('console', m => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  page.on('pageerror', e => consoleErrors.push(String(e)));

  console.log(`\n=== ${size.name} (${size.width}x${size.height}) ===`);
  for (const route of PAGES) {
    consoleErrors.length = 0;
    const file = path.join(dir, (route === '/' ? 'home' : route.slice(1).replace(/\//g, '-')) + '.png');
    try {
      await page.goto(base + route, { waitUntil: 'networkidle', timeout: 45000 });
    } catch {
      /* networkidle never settles on a page that polls; the load is enough. */
      await page.waitForLoadState('domcontentloaded');
    }
    await page.waitForTimeout(600);           /* charts and animations settle */

    const m = await page.evaluate(() => {
      const d = document.documentElement;
      /* Every element whose right edge is past the viewport, named so the fix
         is obvious from the report alone. */
      const over = [];
      for (const el of document.querySelectorAll('body *')) {
        const r = el.getBoundingClientRect();
        if (r.width === 0 || r.height === 0) continue;
        const style = getComputedStyle(el);
        if (style.position === 'fixed' || style.visibility === 'hidden') continue;
        if (r.right > d.clientWidth + 1 || r.left < -1) {
          over.push({
            tag: el.tagName.toLowerCase(),
            cls: (typeof el.className === 'string' ? el.className : '').slice(0, 60),
            right: Math.round(r.right), left: Math.round(r.left),
          });
        }
      }
      return {
        scrollWidth: d.scrollWidth,
        clientWidth: d.clientWidth,
        /* Only the outermost offenders matter: a child of an overflowing
           parent is not its own bug. */
        over: over.filter(o => !over.some(p => p !== o && o.cls && p.cls && o.cls.includes(p.cls)))
                  .slice(0, 6),
        title: document.title,
      };
    });

    await page.screenshot({ path: file, fullPage: true });

    const overflow = m.scrollWidth - m.clientWidth;
    const flag = overflow > 1 ? `  <-- OVERFLOWS BY ${overflow}px` : '';
    if (overflow > 1) problems += 1;
    console.log(`  ${route.padEnd(20)} ${String(m.scrollWidth).padStart(5)}/${m.clientWidth}${flag}`);
    if (overflow > 1) {
      for (const o of m.over) console.log(`      ${o.tag}.${o.cls} right=${o.right}`);
    }
    if (consoleErrors.length) {
      problems += 1;
      console.log(`      CONSOLE: ${consoleErrors.slice(0, 3).join(' | ').slice(0, 200)}`);
    }
  }
  await context.close();
}

await browser.close();
console.log(problems ? `\n${problems} page(s) with a problem.` : '\nNo overflow, no console errors.');
process.exit(problems ? 1 : 0);
