// Fetch a page with a real Chromium via Playwright and dump its text.
// Usage: NODE_PATH=<tools>/node_modules node scripts/fetch_page.cjs <url> <outdir>
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

(async () => {
  const url = process.argv[2];
  const outDir = process.argv[3] || '.research';
  if (!url) throw new Error('usage: fetch_page.cjs <url> [outdir]');

  const headless = process.env.PW_HEADED !== '1';
  const browser = await chromium.launch({
    headless,
    args: ['--disable-blink-features=AutomationControlled'],
  });
  const context = await browser.newContext({
    locale: 'zh-CN',
    timezoneId: 'Asia/Shanghai',
    viewport: { width: 1280, height: 2000 },
    userAgent:
      process.env.PW_UA ||
      'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 ' +
        '(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    extraHTTPHeaders: { 'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8' },
  });
  const page = await context.newPage();

  let status = null;
  page.on('response', (r) => {
    if (r.request().isNavigationRequest()) status = r.status();
  });

  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(4000);

  // Scroll a few times so lazy-rendered article bodies load.
  for (let i = 0; i < 6; i++) {
    await page.evaluate(() => window.scrollBy(0, 2500));
    await page.waitForTimeout(600);
  }

  const title = await page.title();
  const text = await page.evaluate(() => {
    const selectors = [
      '.Post-RichText',
      '.RichText',
      'article',
      '.article-content',
      '.QuestionAnswer-content',
    ];
    for (const sel of selectors) {
      const el = document.querySelector(sel);
      if (el && el.innerText && el.innerText.trim().length > 200) return el.innerText;
    }
    return document.body ? document.body.innerText : '';
  });

  fs.mkdirSync(outDir, { recursive: true });
  fs.writeFileSync(
    path.join(outDir, 'page.txt'),
    `URL: ${page.url()}\nTITLE: ${title}\nSTATUS: ${status}\nCHARS: ${text.length}\n\n${text}`,
    'utf8'
  );
  await page.screenshot({ path: path.join(outDir, 'page.png'), fullPage: false });

  console.log('URL:', page.url());
  console.log('TITLE:', title);
  console.log('STATUS:', status);
  console.log('CHARS:', text.length);
  console.log('---PREVIEW---');
  console.log(text.slice(0, 3000));

  await browser.close();
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
