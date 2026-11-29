// Adapted from https://gist.github.com/georgerieh/08b0c5160e924bbfaff53050b9f81089
// Run in the browser DevTools console on a Meta legal page you are viewing manually.
// Downloads links.txt with the page's outbound links, de-duplicated, without
// #fragments, and filtered to Meta legal/policy pages (login/settings pages
// excluded). It reads only the page already open in your browser and fetches nothing.
const META_DOMAINS = ['facebook.com', 'meta.com', 'instagram.com', 'whatsapp.com', 'messenger.com'];
const LEGAL = /\/(legal|terms|privacy|policy|policies|cookies?|community-standards)/i;
const LOGIN = /\/(login|checkpoint|settings|recover|dialog)/i;

const links = [...new Set(
  Array.from(document.querySelectorAll('a'))
    .map(a => a.href)
    .filter(href => href.startsWith('http://') || href.startsWith('https://'))
    .map(href => {
      const url = new URL(href);
      url.hash = '';
      return url;
    })
    .filter(url =>
      META_DOMAINS.some(d => url.hostname === d || url.hostname.endsWith('.' + d)) &&
      LEGAL.test(url.pathname) && !LOGIN.test(url.pathname))
    .map(url => url.toString())
)].sort();

const blob = new Blob([links.join('\n')], { type: 'text/plain;charset=utf-8' });
const url = URL.createObjectURL(blob);
const a = document.createElement('a');
a.href = url;
a.download = 'links.txt';
document.body.appendChild(a);
a.click();
a.remove();
setTimeout(() => URL.revokeObjectURL(url), 1000);
console.log(`${links.length} legal/policy links saved to links.txt`);
