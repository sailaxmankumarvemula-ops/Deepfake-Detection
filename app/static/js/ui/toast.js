// Dismissible notifications (errors explain what went wrong and what to do next).
export function toast(message, { kind = "error", timeout = 7000 } = {}) {
  const root = document.getElementById("toasts");
  if (!root) return () => {};
  const duplicate = [...root.children].find((n) => n.dataset.message === message);
  if (duplicate) return () => {};

  const node = document.createElement("div");
  node.className = kind === "info" ? "toast info" : "toast";
  node.dataset.message = message;
  node.setAttribute("role", kind === "error" ? "alert" : "status");
  const text = document.createElement("p");
  text.textContent = message;
  const close = document.createElement("button");
  close.type = "button";
  close.setAttribute("aria-label", "Dismiss notification");
  close.textContent = "×";

  let timer = 0;
  const dismiss = () => {
    clearTimeout(timer);
    if (node.classList.contains("is-out")) return;
    node.classList.add("is-out");
    setTimeout(() => node.remove(), 300);
  };
  close.addEventListener("click", dismiss);
  node.append(text, close);
  root.append(node);
  timer = setTimeout(dismiss, timeout);
  return dismiss;
}

export function clearToasts() {
  document.querySelectorAll("#toasts .toast").forEach((n) => n.remove());
}
