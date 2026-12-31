const MOVES = ["rock", "paper", "scissors"];
const WIN_SCORE = 3;
const $ = (id) => document.getElementById(id);
const cap = (word) => word[0].toUpperCase() + word.slice(1);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const video = $("cameraVideo");
const canvas = document.createElement("canvas");
const context = canvas.getContext("2d", { willReadFrequently: true });
let stream = null;
let playerScore = 0;
let opponentScore = 0;
let roundNumber = 0;
let latestGesture = null;
let latestGestureAt = 0;
let stableLabel = null;
let stableFrames = 0;
let loopRunning = false;
let roundRunning = false;
let matchComplete = false;
let modelReady = false;
let latestFrame = null;
let toastTimer;

function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.classList.add("visible");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove("visible"), 2900);
}

/* Computer's hand: idle shows a "?", shaking and reveal show the photos */
function setHand(state, move) {
  const stage = $("handStage");
  const image = $("handImage");
  stage.dataset.state = state;
  if (state === "idle") {
    image.hidden = true;
    $("handEmpty").hidden = false;
    return;
  }
  $("handEmpty").hidden = true;
  image.hidden = false;
  image.src = `${state === "shaking" ? "rock" : move}.svg`;
  image.alt = state === "reveal" ? `Computer plays ${move}` : "";
}

function setCameraStatus(live) {
  const status = $("cameraStatus");
  status.classList.toggle("camera-live", live);
  status.innerHTML = `<span class="status-dot"></span>${live ? "Camera live" : "Camera off"}`;
}

function setPanelResult(outcome) {
  $("playerPanel").classList.toggle("winner", outcome === "win");
  $("opponentPanel").classList.toggle("winner", outcome === "loss");
}

function showGesture(label, confidence) {
  if (label === "noise" || confidence < 0.55) {
    stableLabel = null;
    stableFrames = 0;
    latestGesture = null;
    $("predictionText").textContent = "Show rock, paper or scissors";
    return;
  }
  if (!MOVES.includes(label)) return;
  if (label === stableLabel) stableFrames += 1;
  else {
    stableLabel = label;
    stableFrames = 1;
  }
  if (stableFrames >= 2) {
    latestGesture = label;
    latestGestureAt = Date.now();
    $("predictionText").textContent = `${cap(label)} (${Math.round(confidence * 100)}%)`;
    if (!roundRunning) $("cameraHint").textContent = "Gesture ready";
  }
}

async function predictionLoop() {
  if (loopRunning) return;
  loopRunning = true;
  while (stream && video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
    const width = 320;
    const height = Math.round(width * video.videoHeight / video.videoWidth);
    canvas.width = width;
    canvas.height = height;
    context.save();
    context.translate(width, 0);
    context.scale(-1, 1);
    context.drawImage(video, 0, 0, width, height);
    context.restore();
    latestFrame = canvas.toDataURL("image/jpeg", 0.82);
    try {
      const response = await fetch("/api/predict", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: latestFrame }),
      });
      if (!response.ok) {
        const result = await response.json();
        throw new Error(result.error || "Prediction request failed");
      }
      const result = await response.json();
      showGesture(result.label, result.confidence);
    } catch (error) {
      console.error(error);
      $("predictionText").textContent = "Model connection lost";
      $("modelStatus").textContent = "Model error. Restart the server.";
      $("modelStatus").classList.remove("ready");
      $("playButton").disabled = true;
      break;
    }
    await wait(240);
  }
  loopRunning = false;
}

async function enableCamera() {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
    video.srcObject = null;
    $("cameraStage").classList.remove("camera-on");
    $("feedbackBar").hidden = true;
    setCameraStatus(false);
    $("cameraButton").textContent = "Turn on camera";
    $("predictionText").textContent = "Waiting for camera";
    $("playButton").disabled = true;
    latestGesture = null;
    latestFrame = null;
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    video.srcObject = stream;
    await video.play();
    $("cameraStage").classList.add("camera-on");
    $("feedbackBar").hidden = false;
    setCameraStatus(true);
    $("cameraButton").textContent = "Turn off camera";
    $("predictionText").textContent = "Show a gesture";
    $("cameraHint").textContent = "Keep your hand inside the frame";
    $("playButton").disabled = !modelReady;
    predictionLoop();
  } catch (error) {
    stream = null;
    showToast("Camera permission was blocked or no camera was found.");
    console.error(error);
  }
}

function outcomeFor(player, opponent) {
  if (player === opponent) return "tie";
  if ((player === "rock" && opponent === "scissors") || (player === "paper" && opponent === "rock") || (player === "scissors" && opponent === "paper")) return "win";
  return "loss";
}

function setPips(id, count) {
  $(id).querySelectorAll("i").forEach((pip, index) => pip.classList.toggle("on", index < count));
}

function updateScores() {
  $("playerScore").textContent = playerScore;
  $("opponentScore").textContent = opponentScore;
  setPips("playerPips", playerScore);
  setPips("opponentPips", opponentScore);
}

function showMoveChips(player, opponent) {
  $("playerMoveChip").hidden = false;
  $("playerMoveText").textContent = cap(player);
  $("opponentMoveChip").hidden = false;
  $("opponentMoveText").textContent = cap(opponent);
}

function hideMoveChips() {
  $("playerMoveChip").hidden = true;
  $("opponentMoveChip").hidden = true;
}

async function playRound() {
  if (roundRunning || !stream) return;
  if (matchComplete) {
    playerScore = 0;
    opponentScore = 0;
    roundNumber = 0;
    matchComplete = false;
    updateScores();
  }
  roundRunning = true;
  latestGesture = null;
  stableLabel = null;
  stableFrames = 0;
  hideMoveChips();
  setPanelResult(null);
  $("playButton").disabled = true;
  $("roundLabel").textContent = `Round ${roundNumber + 1}`;
  $("resultDescription").textContent = "Hold your move inside the frame.";
  $("opponentMessage").textContent = "Choosing a move…";
  $("opponentStatus").textContent = "Shaking";
  setHand("shaking");
  for (let remaining = 3; remaining > 0; remaining -= 1) {
    $("cameraHint").textContent = `Show your move: ${remaining}`;
    $("resultTitle").textContent = String(remaining);
    await wait(850);
  }

  if (!latestGesture || Date.now() - latestGestureAt > 800) {
    $("resultTitle").textContent = "No clear move";
    $("resultDescription").textContent = "Try again and hold your hand in the center of the frame.";
    $("opponentMessage").textContent = "Couldn't see your move.";
    $("opponentStatus").textContent = "Waiting";
    $("roundLabel").textContent = roundNumber ? `Round ${roundNumber} done` : "First to 3 wins";
    setHand("idle");
    $("cameraHint").textContent = "Keep your hand inside the frame";
    roundRunning = false;
    $("playButton").disabled = false;
    return;
  }

  const playerMove = latestGesture;
  const opponentMove = MOVES[Math.floor(Math.random() * MOVES.length)];
  const outcome = outcomeFor(playerMove, opponentMove);
  roundNumber += 1;
  showMoveChips(playerMove, opponentMove);
  setHand("reveal", opponentMove);
  $("opponentStatus").textContent = "Played";
  $("opponentMessage").textContent = cap(opponentMove);
  $("roundLabel").textContent = `Round ${roundNumber}`;
  $("resultTitle").textContent = `${cap(playerMove)} vs ${cap(opponentMove)}`;
  $("resultDescription").textContent = "";
  await wait(700);

  setPanelResult(outcome);
  if (outcome === "win") {
    playerScore += 1;
    $("resultTitle").textContent = "You win this round";
  } else if (outcome === "loss") {
    opponentScore += 1;
    $("resultTitle").textContent = "Computer wins this round";
  } else {
    $("resultTitle").textContent = "Tie";
  }
  updateScores();

  if (playerScore === WIN_SCORE || opponentScore === WIN_SCORE) {
    matchComplete = true;
    const playerWonMatch = playerScore === WIN_SCORE;
    $("roundLabel").textContent = playerWonMatch ? "You won the match" : "Computer won the match";
    $("resultTitle").textContent = playerWonMatch ? "You win the match" : "Computer wins the match";
    $("resultDescription").textContent = `Final score ${playerScore} to ${opponentScore}. Play again?`;
    $("playButtonText").textContent = "Play again";
  } else {
    $("resultDescription").textContent = outcome === "tie" ? "Same move. Go again." : `Score is ${playerScore} to ${opponentScore}.`;
    $("playButtonText").textContent = "Next round";
  }
  $("cameraHint").textContent = "Keep your hand inside the frame";
  roundRunning = false;
  $("playButton").disabled = false;
}

async function init() {
  setHand("idle");
  try {
    const response = await fetch("/api/status");
    const status = await response.json();
    modelReady = status.modelLoaded;
    $("modelStatus").textContent = status.modelLoaded ? "Model ready" : "Model checkpoint not found";
    $("modelStatus").classList.toggle("ready", status.modelLoaded);
    if (!status.modelLoaded) showToast("Train the model first, then restart the local server.");
  } catch (error) {
    $("modelStatus").textContent = "Local model offline";
  }
}

async function saveFeedback(label, button) {
  if (!latestFrame) {
    showToast("Turn on the camera first.");
    return;
  }
  button.disabled = true;
  try {
    const response = await fetch("/api/feedback", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: latestFrame, label }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not save frame");
    showToast(`Saved as ${label}. ${result.count} ${label} webcam examples collected.`);
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
  }
}

$("cameraButton").addEventListener("click", enableCamera);
$("playButton").addEventListener("click", playRound);
document.querySelectorAll("[data-feedback]").forEach((button) => {
  button.addEventListener("click", () => saveFeedback(button.dataset.feedback, button));
});

window.addEventListener("beforeunload", () => stream?.getTracks().forEach((track) => track.stop()));
init();

