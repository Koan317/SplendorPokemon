// 卡牌与精灵球移动动画

function calculateReserveSlotOffset(targetEl, slotIndex){
  if (!targetEl) return { offsetX: 0, offsetY: 0 };
  if (slotIndex !== 0 && slotIndex !== 2) return { offsetX: 0, offsetY: 0 };

  const targetRect = targetEl.getBoundingClientRect();
  if (!targetRect.width) return { offsetX: 0, offsetY: 0 };

  const rootStyles = getComputedStyle(document.documentElement);
  const targetStyles = getComputedStyle(targetEl);
  const miniWidth = parseFloat(rootStyles.getPropertyValue("--mini-card-w")) || targetRect.width / 3;
  const gap = parseFloat(targetStyles.columnGap || targetStyles.gap || "0") || 0;

  const contentWidth = miniWidth * 3 + gap * 2;
  const leftPadding = Math.max(0, (targetRect.width - contentWidth) / 2);
  const slotCenterX = targetRect.left + leftPadding + miniWidth * (slotIndex + 0.5) + gap * slotIndex;
  const targetCenterX = targetRect.left + targetRect.width / 2;

  return { offsetX: slotCenterX - targetCenterX, offsetY: 0 };
}

function animateCardMove(startEl, targetEl, duration = 800, options = {}){
  if (!startEl || !targetEl) return Promise.resolve();
  const startRect = startEl.getBoundingClientRect();
  const targetRect = targetEl.getBoundingClientRect();
  if (!startRect.width || !targetRect.width) return Promise.resolve();

  const startCenter = {
    x: startRect.left + startRect.width / 2,
    y: startRect.top + startRect.height / 2,
  };
  const targetCenter = {
    x: targetRect.left + targetRect.width / 2 + (options.offsetX || 0),
    y: targetRect.top + targetRect.height / 2 + (options.offsetY || 0),
  };

  const rootStyles = getComputedStyle(document.documentElement);
  const miniWidth = parseFloat(rootStyles.getPropertyValue("--mini-card-w"));
  const miniHeight = parseFloat(rootStyles.getPropertyValue("--mini-card-h"));

  const targetWidth = Number.isFinite(miniWidth) && miniWidth > 0 ? miniWidth : targetRect.width;
  const targetHeight = Number.isFinite(miniHeight) && miniHeight > 0 ? miniHeight : targetRect.height;

  const scaleX = targetWidth / startRect.width;
  const scaleY = targetHeight / startRect.height;
  const scale = Math.min(scaleX, scaleY);

  const clone = startEl.cloneNode(true);
  clone.classList.add("flying-card");
  Object.assign(clone.style, {
    position: "fixed",
    left: `${startRect.left}px`,
    top: `${startRect.top}px`,
    width: `${startRect.width}px`,
    height: `${startRect.height}px`,
    transform: "translate(0,0) scale(1)",
    transformOrigin: "center center",
    transition: `transform ${Math.min(duration, 1000)}ms ease, opacity ${Math.min(duration, 1000)}ms ease`,
    zIndex: 9999,
    margin: "0",
    opacity: "1",
    visibility: "visible",
  });

  document.body.appendChild(clone);
  startEl.style.visibility = "hidden";

  const dx = targetCenter.x - startCenter.x;
  const dy = targetCenter.y - startCenter.y;

  // 强制一次回流，确保过渡生效
  clone.getBoundingClientRect();

  requestAnimationFrame(() => {
    clone.style.transform = `translate(${dx}px, ${dy}px) scale(${scale})`;
    clone.style.opacity = "0.92";
  });

  return new Promise(resolve => {
    const cleanup = () => { clone.remove(); resolve(); };
    clone.addEventListener("transitionend", cleanup, { once: true });
    setTimeout(cleanup, duration + 50);
  });
}

function animateTokenMove(startEl, targetEl, duration = 600){
  if (!startEl || !targetEl) return Promise.resolve();
  const startRect = startEl.getBoundingClientRect();
  const targetRect = targetEl.getBoundingClientRect();
  if (!startRect.width || !targetRect.width) return Promise.resolve();

  const startCenter = {
    x: startRect.left + startRect.width / 2,
    y: startRect.top + startRect.height / 2,
  };
  const targetCenter = {
    x: targetRect.left + targetRect.width / 2,
    y: targetRect.top + targetRect.height / 2,
  };

  const scaleX = targetRect.width / startRect.width;
  const scaleY = targetRect.height / startRect.height;
  const scale = Math.min(scaleX, scaleY);

  const clone = startEl.cloneNode(true);
  clone.classList.add("flying-card");
  Object.assign(clone.style, {
    position: "fixed",
    left: `${startRect.left}px`,
    top: `${startRect.top}px`,
    width: `${startRect.width}px`,
    height: `${startRect.height}px`,
    transform: "translate(0,0) scale(1)",
    transformOrigin: "center center",
    transition: `transform ${Math.min(duration, 1000)}ms ease, opacity ${Math.min(duration, 1000)}ms ease`,
    zIndex: 9999,
    margin: "0",
    opacity: "1",
    visibility: "visible",
  });

  document.body.appendChild(clone);

  const dx = targetCenter.x - startCenter.x;
  const dy = targetCenter.y - startCenter.y;

  clone.getBoundingClientRect();

  clone.style.transform = `translate(${dx}px, ${dy}px) scale(${scale})`;
  clone.style.opacity = "0";

  return new Promise((resolve) => {
    const cleanup = () => {
      clone.remove();
      resolve();
    };

    clone.addEventListener("transitionend", cleanup, { once: true });
    setTimeout(cleanup, duration + 50);
  });
}

function animateTokenBatch(movements, duration = 600){
  if (!Array.isArray(movements) || movements.length === 0) return Promise.resolve();
  return Promise.all(movements.map(({ start, target }) => animateTokenMove(start, target, duration)));
}
