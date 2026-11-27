import { Marked } from "marked";
import DOMPurify from "dompurify";
import hljs from "highlight.js/lib/common";

const marked = new Marked({ gfm: true, breaks: false });

marked.use({
  renderer: {
    code({ text, lang }) {
      const language = (lang ?? "").split(/\s/)[0];
      let html: string;
      try {
        html =
          language && hljs.getLanguage(language)
            ? hljs.highlight(text, { language }).value
            : hljs.highlightAuto(text).value;
      } catch {
        html = escape(text);
      }
      const label = escape(language || "code");
      return `<div class="code"><div class="code-head"><span>${label}</span><button class="copy-code" type="button">Copy</button></div><pre><code class="hljs">${html}</code></pre></div>`;
    },
  },
});

function escape(s: string) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
}

/** Close an unterminated code fence so partially streamed output renders sanely. */
function closeFences(md: string) {
  const fences = md.match(/^\s*```/gm)?.length ?? 0;
  return fences % 2 ? md + "\n```" : md;
}

export function renderMarkdown(md: string): string {
  const html = marked.parse(closeFences(md), { async: false }) as string;
  return DOMPurify.sanitize(html, { ADD_ATTR: ["target"] });
}

/**
 * A Hugging Face model card: relative links and images point at the repo,
 * and every link opens outside the app.
 */
export function renderCard(md: string, repo: string): string {
  const html = renderMarkdown(md);
  const doc = new DOMParser().parseFromString(`<div>${html}</div>`, "text/html");
  const abs = (u: string, kind: "resolve" | "blob") =>
    /^(https?:|data:|mailto:|#)/i.test(u) ? u : `https://huggingface.co/${repo}/${kind}/main/${u.replace(/^\.?\//, "")}`;
  doc.querySelectorAll("img").forEach((img) => {
    const src = img.getAttribute("src");
    if (src) img.setAttribute("src", abs(src, "resolve"));
    img.setAttribute("loading", "lazy");
  });
  doc.querySelectorAll("a").forEach((a) => {
    const href = a.getAttribute("href");
    if (href && !href.startsWith("#")) a.setAttribute("href", abs(href, "blob"));
    a.setAttribute("target", "_blank");
    a.setAttribute("rel", "noreferrer");
  });
  return doc.body.firstElementChild!.innerHTML;
}
