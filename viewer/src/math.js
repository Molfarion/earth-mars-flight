// Mathematical symbols in the texts of the page, set in LaTeX (KaTeX, vendor/katex).

import katex from "katex";

const SYMBOLS = {
  "Δv": "\\Delta v",
  "φ₀": "\\varphi_0",
  "φ": "\\varphi",
  "v∞": "v_\\infty",
  "C₃": "C_3",
  "Iпит": "I_{\\text{пит}}",
};
const PATTERN = new RegExp(`(${Object.keys(SYMBOLS).join("|")})`); // φ₀ goes before φ

// rendered once: the live values change every frame
const html = {};
for (const [symbol, tex] of Object.entries(SYMBOLS)) {
  html[symbol] = katex.renderToString(tex, { strict: false, output: "html" });
}

// Show the text in the element, the symbols in LaTeX.
export function setMath(element, text) {
  if (element.dataset.text === text) return;
  element.dataset.text = text;
  element.replaceChildren(
    ...text.split(PATTERN).filter(Boolean).map((part) => {
      if (!(part in html)) return document.createTextNode(part);
      const span = document.createElement("span");
      span.className = "math";
      span.innerHTML = html[part];
      return span;
    }),
  );
}
