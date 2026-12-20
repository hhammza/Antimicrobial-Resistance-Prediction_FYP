/* Open the floating assistant, ask one question, and photograph the result at
   phone and desktop width. This is the check the overflow sweep cannot make:
   whether a formatted answer actually looks right. */
import { chromium } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';

const args = process.argv.slice(2);
const at = args.indexOf('--base');
const base = (at === -1 ? 'http://127.0.0.1:5173' : args[at + 1]).replace(/\/$/, '');
const out = path.resolve(import.meta.dirname, '..', 'screenshots', 'assistant');
await mkdir(out, { recursive: true });

const browser = await chromium.launch({ channel: 'chrome' });

for (const size of [{ n: 'mobile-360', w: 360, h: 740, m: true },
                    { n: 'desktop-1280', w: 1280, h: 900, m: false }]) {
  const ctx = await browser.newContext({
    viewport: { width: size.w, height: size.h }, isMobile: size.m, hasTouch: size.m,
  });
  const page = await ctx.newPage();
  await page.goto(base + '/models', { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(800);

  await page.screenshot({ path: path.join(out, `${size.n}-1-launcher.png`) });

  await page.getByRole('button', { name: /open the project assistant/i }).click();
  await page.waitForTimeout(400);
  await page.screenshot({ path: path.join(out, `${size.n}-2-open.png`) });

  await page.getByLabel(/your question about this project/i)
            .fill('Which model is served in the backend?');
  await page.getByRole('button', { name: /send the question/i }).click();
  await page.waitForSelector('.answer-body', { timeout: 90000 });
  await page.waitForTimeout(500);
  await page.screenshot({ path: path.join(out, `${size.n}-3-answer.png`) });

  const m = await page.evaluate(() => {
    const d = document.documentElement;
    const p = document.querySelector('.assistant-panel');
    const body = document.querySelector('.assistant-panel-body');
    return {
      overflow: d.scrollWidth - d.clientWidth,
      panel: p ? { w: Math.round(p.getBoundingClientRect().width),
                   h: Math.round(p.getBoundingClientRect().height) } : null,
      bodyScrolls: body ? body.scrollHeight > body.clientHeight : null,
      blocks: [...document.querySelectorAll('.answer-body > *')].map(e => e.tagName.toLowerCase()),
      codeBlocks: document.querySelectorAll('.answer-code').length,
      cites: document.querySelectorAll('.answer-cite').length,
    };
  });
  console.log(size.n, JSON.stringify(m));
  await ctx.close();
}
await browser.close();
