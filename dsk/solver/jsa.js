'use strict';
/*
 * duck.ai "jsa" challenge solver.
 *
 * Reads {"js": "<challenge source>", "userAgent": "<ua>"} on stdin and writes
 * the challenge's raw result (server_hashes / client_hashes / signals / meta)
 * as JSON on stdout. Hashing and base64 packing happen in Python.
 *
 * The challenge inspects a handful of DOM truths and turns them into numbers,
 * and DuckDuckGo verifies those numbers exactly, so the stubs below have to
 * reproduce what a normal (non-automated) Chrome reports:
 *
 *   - navigator.webdriver === false
 *   - window.top is a real Window with no "shadow" `_X` aliases
 *   - an iframe's contentWindow has no `get` member (a Proxy-based fake would
 *     return one, which is exactly what the probe is looking for)
 *
 * No jsdom, no browser, no npm dependencies.
 */

const vm = require('vm');
const fs = require('fs');

const PRELUDE = String.raw`
const g = globalThis;
g.window = g;
g.self = g;
g.top = g;
g.parent = g;
g.frames = g;
g.name = '';
g.origin = 'https://duck.ai';
g.isSecureContext = true;
try {
  Object.defineProperty(g, Symbol.toStringTag, { value: 'Window', configurable: true });
} catch (e) {}

class Element {
  constructor(tagName) {
    this.tagName = String(tagName || '').toUpperCase();
    this.nodeName = this.tagName;
    this.nodeType = 1;
    this.__children = [];
    this.parentNode = null;
    this.attributes = {};
    this.style = new CSSStyleDeclaration();
    this.dataset = {};
    this.__html = '';
  }
  get children() { return this.__children; }
  get childNodes() { return this.__children; }
  get firstChild() { return this.__children[0] || null; }
  get lastChild() { return this.__children[this.__children.length - 1] || null; }
  get offsetWidth() { return 17; }
  get offsetHeight() { return 35; }
  get clientWidth() { return 17; }
  get clientHeight() { return 35; }
  get scrollWidth() { return 17; }
  get scrollHeight() { return 35; }
  get offsetTop() { return 0; }
  get offsetLeft() { return 0; }
  get offsetParent() { return null; }
  get innerHTML() { return this.__html; }
  set innerHTML(v) { this.__html = String(v); }
  get outerHTML() { return this.__html; }
  get textContent() { return this.__html.replace(/<[^>]*>/g, ''); }
  set textContent(v) { this.__html = String(v); }
  get classList() { return { add() {}, remove() {}, contains() { return false; }, toggle() {} }; }
  appendChild(c) { this.__children.push(c); if (c) c.parentNode = this; return c; }
  insertBefore(c, ref) {
    const i = this.__children.indexOf(ref);
    if (i < 0) this.__children.push(c); else this.__children.splice(i, 0, c);
    if (c) c.parentNode = this;
    return c;
  }
  removeChild(c) {
    const i = this.__children.indexOf(c);
    if (i >= 0) this.__children.splice(i, 1);
    if (c) c.parentNode = null;
    return c;
  }
  replaceChild(n, o) { const i = this.__children.indexOf(o); if (i >= 0) this.__children[i] = n; return o; }
  remove() { if (this.parentNode) this.parentNode.removeChild(this); }
  contains(c) { return this.__children.indexOf(c) >= 0; }
  cloneNode() { return new Element(this.tagName); }
  getAttribute(n) { return n in this.attributes ? this.attributes[n] : null; }
  setAttribute(n, v) { this.attributes[String(n)] = String(v); }
  removeAttribute(n) { delete this.attributes[n]; }
  hasAttribute(n) { return n in this.attributes; }
  querySelector() { return null; }
  querySelectorAll() { return new NodeList([]); }
  getElementsByTagName() { return new NodeList([]); }
  addEventListener() {}
  removeEventListener() {}
  dispatchEvent() { return true; }
  focus() {}
  blur() {}
  click() {}
  getBoundingClientRect() {
    return { width: 17, height: 35, top: 0, left: 0, right: 17, bottom: 35, x: 0, y: 0 };
  }
}
class HTMLElement extends Element {}
class HTMLDivElement extends HTMLElement {}

class NodeList {
  constructor(items) {
    this.length = items.length;
    for (let i = 0; i < items.length; i++) this[i] = items[i];
  }
  item(i) { return this[i] || null; }
  forEach(fn) { for (let i = 0; i < this.length; i++) fn(this[i], i, this); }
}

class CharacterData extends Element {
  constructor(text) { super('#text'); this.nodeType = 3; this.__html = String(text); this.data = String(text); }
}

class CSSStyleDeclaration {
  constructor(cssText) {
    this.__props = Object.create(null);
    this._cssText = '';
    Object.defineProperty(this, 'cssText', {
      get: () => this._cssText,
      set: (v) => {
        this._cssText = String(v || '');
        this.__props = Object.create(null);
        for (const decl of this._cssText.split(';')) {
          const i = decl.indexOf(':');
          if (i > 0) {
            this.__props[decl.slice(0, i).trim().toLowerCase()] = decl.slice(i + 1).trim();
          }
        }
      },
      configurable: true,
    });
  }
  getPropertyValue(name) {
    const key = String(name).trim().toLowerCase();
    return key in this.__props ? this.__props[key] : '';
  }
  setProperty(name, value) { this.__props[String(name).toLowerCase()] = String(value); }
  removeProperty(name) { delete this.__props[String(name).toLowerCase()]; }
  get length() { return Object.keys(this.__props).length; }
  item(i) { return Object.keys(this.__props)[i] || ''; }
}

// Plausible values for a laid-out element; unknown properties honestly return ''.
const COMPUTED_DEFAULTS = {
  display: 'inline-block', visibility: 'hidden', position: 'absolute',
  width: '17px', height: '35px', padding: '8px', margin: '0px',
  'padding-top': '8px', 'padding-left': '8px',
  color: 'rgb(0, 0, 0)', 'font-size': '16px', 'font-family': 'Arial',
  opacity: '1', overflow: 'visible', 'overflow-x': 'visible', 'overflow-y': 'visible',
  top: 'auto', left: 'auto', right: 'auto', bottom: 'auto',
  transform: 'none', 'z-index': 'auto', 'box-sizing': 'content-box',
  'line-height': 'normal', 'text-align': 'start', 'white-space': 'normal',
  'background-color': 'rgba(0, 0, 0, 0)', 'border-width': '0px',
  float: 'none', clear: 'none', direction: 'ltr', 'pointer-events': 'auto',
  'user-select': 'auto', 'letter-spacing': 'normal', 'word-spacing': '0px',
};

function getComputedStyle(el) {
  const decl = new CSSStyleDeclaration();
  decl.cssText = '';
  for (const key of Object.keys(COMPUTED_DEFAULTS)) decl.setProperty(key, COMPUTED_DEFAULTS[key]);
  const inline = el && el.style;
  if (inline && inline.__props) {
    for (const key of Object.keys(inline.__props)) decl.setProperty(key, inline.__props[key]);
  }
  return decl;
}

function makeContentWindow() {
  // Deliberately a plain object with no "get" member: the probe checks for one.
  const w = {};
  w.self = w;
  w.window = w;
  w.top = g;
  w.parent = g;
  w.document = { body: { children: [] }, createElement: createElement, querySelectorAll: () => new NodeList([]) };
  return w;
}

class HTMLIFrameElement extends HTMLElement {
  constructor(tag) {
    super(tag || 'iframe');
    this.srcdoc = '';
    this.src = 'about:srcdoc';
  }
  get contentWindow() { if (!this.__cw) this.__cw = makeContentWindow(); return this.__cw; }
  get contentDocument() { return this.contentWindow.document; }
}

function createElement(tag) {
  tag = String(tag).toLowerCase();
  if (tag === 'div') return new HTMLDivElement('div');
  if (tag === 'iframe' || tag === 'frame') return new HTMLIFrameElement(tag);
  return new HTMLElement(tag);
}

const documentElement = new HTMLElement('html');
const head = new HTMLElement('head');
const body = new HTMLElement('body');
documentElement.appendChild(head);
documentElement.appendChild(body);

g.document = {
  documentElement: documentElement,
  head: head,
  body: body,
  readyState: 'complete',
  visibilityState: 'visible',
  hidden: false,
  cookie: '',
  title: 'DuckDuckGo AI Chat',
  location: { href: 'https://duck.ai/', origin: 'https://duck.ai', protocol: 'https:', host: 'duck.ai', hostname: 'duck.ai', pathname: '/', search: '' },
  createElement: createElement,
  createTextNode: function (t) { return new CharacterData(t); },
  createDocumentFragment: function () { return new Element('#fragment'); },
  querySelector: function () { return documentElement; },
  querySelectorAll: function () { return new NodeList([documentElement, head, body]); },
  getElementById: function () { return null; },
  getElementsByTagName: function () { return new NodeList([]); },
  getElementsByClassName: function () { return new NodeList([]); },
  addEventListener: function () {},
  removeEventListener: function () {},
  hasFocus: function () { return true; },
  elementFromPoint: function () { return body; },
};
g.location = g.document.location;

g.navigator = {
  userAgent: __UA__,
  appVersion: __UA__.replace(/^Mozilla\//, ''),
  appName: 'Netscape',
  appCodeName: 'Mozilla',
  platform: 'Win32',
  product: 'Gecko',
  vendor: 'Google Inc.',
  language: 'en-US',
  languages: ['en-US', 'en'],
  webdriver: false,
  hardwareConcurrency: 8,
  deviceMemory: 8,
  maxTouchPoints: 0,
  cookieEnabled: true,
  onLine: true,
  plugins: { length: 0 },
  mimeTypes: { length: 0 },
  userAgentData: {
    brands: [
      { brand: 'Chromium', version: '149' },
      { brand: 'Google Chrome', version: '149' },
      { brand: 'Not?A_Brand', version: '24' },
    ],
    mobile: false,
    platform: 'Windows',
  },
  javaEnabled: function () { return false; },
};

g.Element = Element;
g.HTMLElement = HTMLElement;
g.HTMLDivElement = HTMLDivElement;
g.HTMLIFrameElement = HTMLIFrameElement;
g.NodeList = NodeList;
g.Node = Element;
g.Text = CharacterData;
g.Document = Element;
g.Window = function Window() {};
g.Window.prototype = Object.create(Object.prototype);

g.performance = { now: function () { return Date.now(); }, timeOrigin: Date.now() };
g.screen = { width: 1920, height: 1080, availWidth: 1920, availHeight: 1040, colorDepth: 24, pixelDepth: 24 };
g.devicePixelRatio = 1;
g.innerWidth = 1920;
g.innerHeight = 937;
g.outerWidth = 1920;
g.outerHeight = 1040;
g.scrollX = 0;
g.scrollY = 0;
g.pageXOffset = 0;
g.pageYOffset = 0;
g.requestAnimationFrame = function (fn) { return setTimeout(function () { fn(Date.now()); }, 16); };
g.cancelAnimationFrame = function (id) { clearTimeout(id); };
g.requestIdleCallback = function (fn) { return setTimeout(function () { fn({ didTimeout: false, timeRemaining: function () { return 50; } }); }, 1); };
g.cancelIdleCallback = function (id) { clearTimeout(id); };
g.matchMedia = function () { return { matches: false, media: '', addListener: function () {}, removeListener: function () {}, addEventListener: function () {}, removeEventListener: function () {} }; };
g.getComputedStyle = getComputedStyle;
g.CSSStyleDeclaration = CSSStyleDeclaration;

function makeStorage() {
  const data = Object.create(null);
  return {
    getItem: (k) => (k in data ? data[k] : null),
    setItem: (k, v) => { data[k] = String(v); },
    removeItem: (k) => { delete data[k]; },
    clear: () => { for (const k of Object.keys(data)) delete data[k]; },
    key: (i) => Object.keys(data)[i] || null,
    get length() { return Object.keys(data).length; },
  };
}
g.localStorage = makeStorage();
g.sessionStorage = makeStorage();
g.chrome = { runtime: {}, csi: function () { return {}; }, loadTimes: function () { return {}; } };
g.navigator.connection = { effectiveType: '4g', rtt: 50, downlink: 10, saveData: false };
g.navigator.getBattery = function () { return Promise.resolve({ charging: true, level: 1 }); };
g.Notification = { permission: 'default', requestPermission: function () { return Promise.resolve('default'); } };
g.crypto = { getRandomValues: function (a) { for (let i = 0; i < a.length; i++) a[i] = Math.floor(Math.random() * 256); return a; } };
g.alert = function () {};
g.HTMLCanvasElement = HTMLElement;
`;

function main() {
  const input = JSON.parse(fs.readFileSync(0, 'utf8'));
  const sandbox = Object.create(null);
  vm.createContext(sandbox, { name: 'duckai' });

  const prelude = PRELUDE.split('__UA__').join(JSON.stringify(input.userAgent || ''));
  vm.runInContext(prelude, sandbox, { filename: 'dom-stub.js' });

  let out;
  try {
    const value = vm.runInContext(input.js, sandbox, {
      filename: 'challenge.js',
      timeout: 20000,
      displayErrors: true,
    });
    if (value && typeof value.then === 'function') {
      value.then(
        (r) => { process.stdout.write(JSON.stringify(r)); },
        (e) => {
          process.stdout.write(JSON.stringify({ __error: String((e && e.stack) || e) }));
          process.exitCode = 1;
        },
      );
    } else {
      out = JSON.stringify(value);
      process.stdout.write(out);
    }
  } catch (e) {
    process.stdout.write(JSON.stringify({ __error: String((e && e.stack) || e) }));
    process.exitCode = 1;
  }
}

main();
