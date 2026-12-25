const selector = document.querySelector(".selector");
selector.hidden = false;
selector.addEventListener("click", (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  const id = button.dataset.index;
  document.querySelector("#mask").src = `assets/mask-${id}.png`;
  document.querySelector("#output").src = `assets/result-${id}.png`;
  for (const item of selector.querySelectorAll("button")) {
    item.setAttribute("aria-pressed", String(item === button));
  }
});

const copy = document.querySelector("#copy");
if (navigator.clipboard) {
  copy.hidden = false;
  copy.addEventListener("click", async () => {
    const code = document.querySelector("#bibtex code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      copy.textContent = "Copied";
    } catch {
      window.getSelection().selectAllChildren(code);
      copy.textContent = "Selected for copying";
    }
    setTimeout(() => { copy.textContent = "Copy BibTeX"; }, 2000);
  });
}
