// Screenshot helper for the UI hill-climb.
// Usage: node shoot.cjs <url> <out.png> <desktop|mobile> [waitMs] [fullPage]
const { chromium } = require('playwright');

const [, , url, out, mode = 'desktop', waitMs = '6000', fullPage = '1'] = process.argv;
const exe = process.env.CHROME_PATH ||
  '/Users/massnomis/Library/Caches/ms-playwright/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing';

(async () => {
  const browser = await chromium.launch({ executablePath: exe, headless: true });
  const desktop = mode === 'desktop';
  const context = await browser.newContext(desktop
    ? { viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 }
    : { viewport: { width: 390, height: 844 }, deviceScaleFactor: 2, isMobile: true, hasTouch: true });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(String(e)));
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(Number(waitMs));
  await page.screenshot({ path: out, fullPage: fullPage === '1' });
  await browser.close();
  if (errors.length) console.error('pageerrors:', errors.slice(0, 5).join(' | '));
})().catch(err => { console.error(err); process.exit(1); });
