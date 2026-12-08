// 对局计时

function formatDuration(ms){
  const totalSeconds = Math.max(0, Math.floor(ms / 1000));
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const pad = (n) => String(n).padStart(2, "0");
  if (hours > 0){
    return `${pad(hours)}:${pad(minutes)}:${pad(seconds)}`;
  }
  return `${pad(minutes)}:${pad(seconds)}`;
}

function getSessionElapsedMs(){
  if (!state?.createdAt) return 0;
  const startTs = new Date(state.createdAt).getTime();
  const endTs = state.sessionEndedAt ? new Date(state.sessionEndedAt).getTime() : Date.now();
  if (!Number.isFinite(startTs) || !Number.isFinite(endTs)) return 0;
  return Math.max(0, endTs - startTs);
}

const SESSION_TIMEOUT_MS = 60 * 60 * 1000; // 60:60（超时）
function formatSessionDuration(ms){
  return ms > SESSION_TIMEOUT_MS ? "超时" : formatDuration(ms);
}

function updateSessionTimerDisplay(){
  if (!el.sessionTimer) return;
  el.sessionTimer.textContent = `⏱ ${formatSessionDuration(getSessionElapsedMs())}`;
}

function ensureSessionTimerTicking(){
  if (!el.sessionTimer) return;
  updateSessionTimerDisplay();
  if (ui.sessionTimerInterval) return;
  ui.sessionTimerInterval = setInterval(updateSessionTimerDisplay, 1000);
}

function resetSessionTimer(){
  if (ui.sessionTimerInterval){
    clearInterval(ui.sessionTimerInterval);
    ui.sessionTimerInterval = null;
  }
  ensureSessionTimerTicking();
}
