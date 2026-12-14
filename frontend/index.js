// ========== CONFIG ==========
// Served by Flask -> same origin (""). Opened straight from disk -> talk to local backend.
const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:5000" : "";
const RING_CIRCUMFERENCE = 251.2; // 2 * PI * r(40), matches the SVG circle

// ========== STATE ==========
let mediaRecorder = null;
let recordingChunks = [];
let recordedBlob = null;
let recordedExt = "webm";
let currentSubject = null;
let sessionId = null;
let isSpeaking = false;
let isSubmitting = false;
let currentAudio = null;
let interviewToken = 0; // bumped on every reset so stale async work is ignored
let workspaceId = loadWorkspaceId(); // id of the user's uploaded documents on the server

// ========== DOM ==========
const $ = (id) => document.getElementById(id);
const welcomeState = $("welcomeState");
const interviewState = $("interviewState");
const subjectBtns = document.querySelectorAll(".subject-btn");
const subjectBadge = $("subjectBadge");
const subjectIcon = $("subjectIcon");
const questionNum = $("questionNum");
const speakingBubble = $("speakingBubble");
const captionText = $("captionText");
const startInterviewBtn = $("startInterviewBtn");
const recordBtn = $("recordBtn");
const micIcon = $("micIcon");
const stopIcon = $("stopIcon");
const recordingStatus = $("recordingStatus");
const submitBtn = $("submitBtn");
const endInterviewBtn = $("endInterviewBtn");
const feedbackSection = $("feedbackSection");
const getFeedbackArea = $("getFeedbackArea");
const getFeedbackBtn = $("getFeedbackBtn");
const feedbackContent = $("feedbackContent");
const feedbackSubject = $("feedbackSubject");
const scoreCircle = $("scoreCircle");
const scoreValue = $("scoreValue");
const feedbackText = $("feedbackText");
const improvementText = $("improvementText");
const newInterviewBtn = $("newInterviewBtn");
const docInputs = document.querySelectorAll(".doc-input");
const docsMessage = $("docsMessage");
const clearDocsBtn = $("clearDocsBtn");
const qaOpenBtn = $("qaOpenBtn");
const qaState = $("qaState");
const qaTopic = $("qaTopic");
const qaCount = $("qaCount");
const qaGenerateBtn = $("qaGenerateBtn");
const qaStatus = $("qaStatus");
const qaList = $("qaList");

const iconMap = {
    "Self Introduction": "fas fa-user text-blue-400",
    "Generative AI": "fas fa-brain text-purple-400",
    "Python": "fab fa-python text-yellow-400",
    "English": "fas fa-language text-green-400",
    "HTML": "fab fa-html5 text-orange-400",
    "CSS": "fab fa-css3-alt text-blue-400",
    "My Documents": "fas fa-file-lines text-pink-400",
};

// ========== UI HELPERS ==========
function showCaption(text) {
    captionText.textContent = text;
    captionText.classList.toggle("hidden", !text);
}

function setSpeaking(on) {
    isSpeaking = on;
    speakingBubble.classList.toggle("hidden", !on);
    if (on) {
        recordBtn.disabled = true;
        recordingStatus.textContent = "Natalie is speaking...";
    }
}

function showInterviewPanel(subject) {
    currentSubject = subject;
    subjectBtns.forEach((btn) => btn.classList.toggle("active", btn.dataset.subject === subject));

    welcomeState.classList.add("hidden");
    qaState.classList.add("hidden");
    interviewState.classList.remove("hidden");
    feedbackSection.classList.add("hidden");

    subjectBadge.textContent = subject;
    subjectIcon.className = (iconMap[subject] || "fas fa-user") + " text-2xl";
    questionNum.textContent = "1";

    setSpeaking(false);
    showCaption("");
    startInterviewBtn.classList.remove("hidden");
    recordBtn.classList.add("hidden");
    recordBtn.disabled = true;
    submitBtn.classList.add("hidden");
    submitBtn.disabled = true;
    endInterviewBtn.disabled = true;
    recordingStatus.textContent = "Click Start Interview to begin";
    if (subject === "My Documents" && !workspaceId) {
        recordingStatus.textContent = "Upload a resume, job description or notes in the sidebar first";
    }
}

function updateQuestionNumber(number) {
    questionNum.textContent = number;
}

function enableRecording() {
    recordBtn.disabled = false;
    endInterviewBtn.disabled = false;
    recordingStatus.textContent = "Click to record";
}

function disableRecording() {
    recordBtn.disabled = true;
    submitBtn.disabled = true;
    submitBtn.classList.add("hidden");
}

function showFeedbackSection() {
    feedbackSection.classList.remove("hidden");
    getFeedbackArea.classList.remove("hidden");
    feedbackContent.classList.add("hidden");
    endInterviewBtn.disabled = true;
    disableRecording();
    recordingStatus.textContent = "Interview ended";
    setSpeaking(false);
}

function displayFeedback(data) {
    const score = Number(data.candidate_score) || 0;
    feedbackSubject.textContent = data.subject || currentSubject;
    scoreValue.textContent = String(score);
    scoreCircle.style.strokeDashoffset = RING_CIRCUMFERENCE * (1 - Math.min(score, 5) / 5);
    feedbackText.textContent = data.feedback || "No feedback available";
    improvementText.textContent = data.areas_of_improvement || "No suggestions available";
    getFeedbackArea.classList.add("hidden");
    feedbackContent.classList.remove("hidden");
}

function resetRecordButton() {
    recordBtn.classList.remove("bg-red-500", "text-white", "recording-active");
    recordBtn.classList.add("bg-zinc-800/80", "text-gray-400");
    micIcon.classList.remove("hidden");
    stopIcon.classList.add("hidden");
}

function resetToWelcome() {
    interviewToken++;
    stopAudio();
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.onstop = null;
        mediaRecorder.stop();
        mediaRecorder.stream.getTracks().forEach((t) => t.stop());
    }
    currentSubject = null;
    sessionId = null;
    isSubmitting = false;
    mediaRecorder = null;
    recordingChunks = [];
    recordedBlob = null;

    subjectBtns.forEach((btn) => btn.classList.remove("active"));
    welcomeState.classList.remove("hidden");
    interviewState.classList.add("hidden");
    qaState.classList.add("hidden");

    resetRecordButton();
    submitBtn.classList.add("hidden");
    setSpeaking(false);
    showCaption("");

    scoreCircle.style.strokeDashoffset = RING_CIRCUMFERENCE;
    getFeedbackBtn.textContent = "Get Feedback";
    getFeedbackBtn.disabled = false;
}

// ========== AUDIO PLAYBACK ==========
function stopAudio() {
    if (currentAudio) {
        currentAudio.pause();
        currentAudio.onended = null;
        currentAudio.onerror = null;
        currentAudio = null;
    }
}

function canStreamMp3() {
    return "MediaSource" in window && MediaSource.isTypeSupported("audio/mpeg");
}

function startPlayback(audio, done) {
    audio.play().catch(() => {
        recordingStatus.textContent = "Browser blocked autoplay - read Natalie's reply below";
        done();
    });
}

// Safari/iOS (no MP3 in MediaSource): download everything, then play.
async function playBuffered(response) {
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    await new Promise((resolve) => {
        const audio = new Audio(url);
        currentAudio = audio;
        const done = () => {
            URL.revokeObjectURL(url);
            if (currentAudio === audio) currentAudio = null;
            resolve();
        };
        audio.onended = done;
        audio.onerror = done;
        startPlayback(audio, done);
    });
}

// Chrome/Edge/Firefox: start playing while the MP3 is still downloading.
function playStreaming(response) {
    return new Promise((resolve) => {
        const mediaSource = new MediaSource();
        const url = URL.createObjectURL(mediaSource);
        const audio = new Audio(url);
        currentAudio = audio;

        const queue = [];
        let sourceBuffer = null;
        let streamDone = false;

        const done = () => {
            URL.revokeObjectURL(url);
            if (currentAudio === audio) currentAudio = null;
            resolve();
        };

        // Append queued chunks one at a time; close the stream once drained.
        const pump = () => {
            if (!sourceBuffer || sourceBuffer.updating) return;
            if (queue.length) {
                try {
                    sourceBuffer.appendBuffer(queue.shift());
                } catch (e) {
                    console.error("appendBuffer failed:", e);
                }
                return;
            }
            if (streamDone && mediaSource.readyState === "open") {
                try {
                    mediaSource.endOfStream();
                } catch (e) {
                    /* already closed */
                }
            }
        };

        mediaSource.addEventListener("sourceopen", () => {
            sourceBuffer = mediaSource.addSourceBuffer("audio/mpeg");
            sourceBuffer.addEventListener("updateend", pump);
            const reader = response.body.getReader();
            (async () => {
                try {
                    while (true) {
                        const { done: finished, value } = await reader.read();
                        if (finished) break;
                        queue.push(value);
                        pump();
                    }
                } catch (e) {
                    console.error("Audio stream interrupted:", e);
                }
                streamDone = true;
                pump();
            })();
        });

        audio.onended = done;
        audio.onerror = done;
        startPlayback(audio, done);
    });
}

async function playAudioResponse(response) {
    stopAudio();
    setSpeaking(true);
    try {
        if (canStreamMp3()) await playStreaming(response);
        else await playBuffered(response);
    } finally {
        setSpeaking(false);
    }
}

// ========== SERVER RESPONSES ==========
// Handles both kinds of reply from /start-interview and /submit-answer:
//   audio/mpeg  -> Natalie's voice (metadata in headers)
//   JSON        -> {retry} when nothing was heard, or {text, tts_failed} when TTS is down
async function handleTurnResponse(response) {
    if (!response.ok) {
        let message = `Server error (${response.status})`;
        try {
            const body = await response.json();
            if (body && body.error) message = body.error;
        } catch (e) {
            /* not JSON */
        }
        throw new Error(message);
    }

    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("audio/mpeg")) {
        const sid = response.headers.get("X-Session-Id");
        if (sid) sessionId = sid;
        const qn = response.headers.get("X-Question-Number");
        if (qn) updateQuestionNumber(qn);
        const captionHeader = response.headers.get("X-Question-Text");
        if (captionHeader) showCaption(decodeURIComponent(captionHeader));
        const complete = response.headers.get("X-Interview-Complete") === "true";
        await playAudioResponse(response);
        return { complete };
    }

    const data = await response.json();
    if (data.retry) return { retry: true, message: data.message };
    if (data.session_id) sessionId = data.session_id;
    if (data.question_number) updateQuestionNumber(data.question_number);
    if (data.text) showCaption(data.text);
    return { complete: Boolean(data.complete) };
}

// ========== RECORDING ==========
function pickRecorderOptions() {
    const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
    const supported = candidates.find((t) => MediaRecorder.isTypeSupported(t));
    return supported ? { mimeType: supported } : {};
}

async function startRecording() {
    let stream;
    try {
        stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
        recordingStatus.textContent = "Microphone access was denied. Allow it in your browser and try again.";
        return;
    }

    const recorder = new MediaRecorder(stream, pickRecorderOptions());
    mediaRecorder = recorder;
    recordingChunks = [];

    recorder.ondataavailable = (e) => {
        if (e.data.size > 0) recordingChunks.push(e.data);
    };
    recorder.onstop = () => {
        const mime = recorder.mimeType || "audio/webm";
        recordedExt = mime.includes("mp4") ? "m4a" : "webm";
        recordedBlob = new Blob(recordingChunks, { type: mime });
        stream.getTracks().forEach((track) => track.stop());
    };

    recorder.start();
    recordBtn.classList.remove("bg-zinc-800/80", "text-gray-400");
    recordBtn.classList.add("bg-red-500", "text-white", "recording-active");
    micIcon.classList.add("hidden");
    stopIcon.classList.remove("hidden");
    recordingStatus.textContent = "Recording...";
    submitBtn.classList.add("hidden");
    endInterviewBtn.disabled = true;
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
        resetRecordButton();
        recordingStatus.textContent = "Recording complete - submit your answer or re-record";
        submitBtn.classList.remove("hidden");
        submitBtn.disabled = false;
        endInterviewBtn.disabled = false;
    }
}

// ========== API CALLS ==========
async function startInterview() {
    const token = ++interviewToken;
    startInterviewBtn.classList.add("hidden");
    recordBtn.classList.remove("hidden");
    recordingStatus.textContent = "Connecting...";

    try {
        const response = await fetch(`${API_BASE}/start-interview`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ subject: currentSubject, workspace_id: workspaceId }),
        });
        await handleTurnResponse(response);
        if (token !== interviewToken) return;
        enableRecording();
    } catch (error) {
        if (token !== interviewToken) return;
        console.error(error);
        sessionId = null;
        recordingStatus.textContent = `Could not start: ${error.message}`;
        setSpeaking(false);
        recordBtn.classList.add("hidden");
        startInterviewBtn.classList.remove("hidden");
    }
}

async function submitAnswer() {
    if (!recordedBlob || isSubmitting || !sessionId) return;
    isSubmitting = true;
    const token = interviewToken;

    disableRecording();
    endInterviewBtn.disabled = true;
    recordingStatus.textContent = "Natalie is thinking...";

    const formData = new FormData();
    formData.append("session_id", sessionId);
    formData.append("audio", recordedBlob, `answer.${recordedExt}`);

    try {
        const response = await fetch(`${API_BASE}/submit-answer`, { method: "POST", body: formData });
        const result = await handleTurnResponse(response);
        if (token !== interviewToken) return;

        recordedBlob = null;
        recordingChunks = [];

        if (result.retry) {
            enableRecording();
            recordingStatus.textContent = result.message;
        } else if (result.complete) {
            showFeedbackSection();
        } else {
            enableRecording();
        }
    } catch (error) {
        if (token !== interviewToken) return;
        console.error(error);
        // Keep the recording so the user can simply press Submit again.
        recordingStatus.textContent = `${error.message}`;
        submitBtn.classList.remove("hidden");
        submitBtn.disabled = false;
        recordBtn.disabled = false;
        endInterviewBtn.disabled = false;
    } finally {
        isSubmitting = false;
    }
}

async function endInterview() {
    if (!confirm("End interview and get feedback?")) return;
    stopAudio();
    setSpeaking(false);
    disableRecording();
    endInterviewBtn.disabled = true;
    recordingStatus.textContent = "Ending interview...";
    await getFeedback();
}

async function getFeedback() {
    const token = interviewToken;
    showFeedbackSection();
    getFeedbackBtn.textContent = "Generating...";
    getFeedbackBtn.disabled = true;

    try {
        const response = await fetch(`${API_BASE}/get-feedback`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ session_id: sessionId }),
        });
        const data = await response.json();
        if (token !== interviewToken) return;
        if (!response.ok || !data.success) throw new Error(data.error || "Could not generate feedback");
        displayFeedback(data.feedback);
        getFeedbackBtn.textContent = "Get Feedback";
        getFeedbackBtn.disabled = false;
    } catch (error) {
        if (token !== interviewToken) return;
        console.error(error);
        getFeedbackBtn.textContent = "Error - Retry";
        getFeedbackBtn.disabled = false;
    }
}

// ========== DOCUMENTS (RAG) ==========
function loadWorkspaceId() {
    try {
        return sessionStorage.getItem("workspaceId");
    } catch (e) {
        return null;
    }
}

function saveWorkspaceId(id) {
    workspaceId = id || null;
    try {
        if (workspaceId) sessionStorage.setItem("workspaceId", workspaceId);
        else sessionStorage.removeItem("workspaceId");
    } catch (e) {
        /* storage unavailable: documents just won't survive a page refresh */
    }
}

function showDocsMessage(text, isError = false) {
    docsMessage.textContent = text || "";
    docsMessage.classList.toggle("hidden", !text);
    docsMessage.classList.toggle("text-red-400", isError);
    docsMessage.classList.toggle("text-zinc-400", !isError);
}

function renderDocuments(summary) {
    const docs = summary || {};
    docInputs.forEach((input) => {
        const status = input.closest(".doc-slot").querySelector(".doc-status");
        const info = docs[input.dataset.kind];
        status.textContent = info ? `${info.filename} (${info.chunks} parts)` : "Click to upload";
        status.classList.toggle("text-green-400", Boolean(info));
        status.classList.toggle("text-zinc-500", !info);
    });
    const hasDocs = Object.keys(docs).length > 0;
    clearDocsBtn.classList.toggle("hidden", !hasDocs);
    qaOpenBtn.disabled = !hasDocs;
}

async function refreshDocuments() {
    if (!workspaceId) {
        renderDocuments({});
        return;
    }
    try {
        const response = await fetch(`${API_BASE}/documents?workspace_id=${encodeURIComponent(workspaceId)}`);
        const data = await response.json();
        renderDocuments(response.ok ? data.documents : {});
    } catch (e) {
        renderDocuments({});
    }
}

async function uploadDocument(input) {
    const file = input.files[0];
    if (!file) return;
    const status = input.closest(".doc-slot").querySelector(".doc-status");
    status.textContent = "Uploading...";
    showDocsMessage("");

    const formData = new FormData();
    formData.append("kind", input.dataset.kind);
    formData.append("file", file);
    if (workspaceId) formData.append("workspace_id", workspaceId);

    try {
        const response = await fetch(`${API_BASE}/upload`, { method: "POST", body: formData });
        const data = await response.json().catch(() => ({}));
        if (!response.ok || !data.success) throw new Error(data.error || `Upload failed (${response.status})`);
        saveWorkspaceId(data.workspace_id);
        renderDocuments(data.documents);
    } catch (error) {
        console.error(error);
        showDocsMessage(error.message, true);
        await refreshDocuments(); // put the previous file name back
    } finally {
        input.value = ""; // lets the same file be chosen again
    }
}

async function clearDocuments() {
    if (!workspaceId || !confirm("Remove your uploaded documents from this session?")) return;
    try {
        await fetch(`${API_BASE}/documents?workspace_id=${encodeURIComponent(workspaceId)}`, { method: "DELETE" });
    } catch (e) {
        /* the server drops idle workspaces on its own */
    }
    saveWorkspaceId(null);
    renderDocuments({});
    showDocsMessage("");
    qaList.replaceChildren();
    qaStatus.textContent = "";
}

// ========== Q&A GENERATOR ==========
function showQaPanel() {
    resetToWelcome();
    welcomeState.classList.add("hidden");
    qaState.classList.remove("hidden");
}

function renderQa(items) {
    // textContent only: model output is never inserted as HTML.
    qaList.replaceChildren(
        ...items.map((item, index) => {
            const details = document.createElement("details");
            details.className = "bg-zinc-900/30 rounded-xl border border-zinc-800/50 p-4";
            const summary = document.createElement("summary");
            summary.className = "cursor-pointer font-medium text-white text-sm";
            summary.textContent = `${index + 1}. ${item.question}`;
            const answer = document.createElement("p");
            answer.className = "mt-3 text-gray-300 text-sm leading-relaxed";
            answer.textContent = item.answer;
            details.append(summary, answer);
            return details;
        })
    );
}

async function generateQa() {
    if (!workspaceId) {
        qaStatus.textContent = "Upload a document first.";
        return;
    }
    qaGenerateBtn.disabled = true;
    qaStatus.textContent = "Writing questions...";
    qaList.replaceChildren();
    try {
        const response = await fetch(`${API_BASE}/generate-qa`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                workspace_id: workspaceId,
                count: Number(qaCount.value),
                topic: qaTopic.value.trim(),
            }),
        });
        const data = await response.json().catch(() => ({}));
        if (!response.ok || !data.success) throw new Error(data.error || `Server error (${response.status})`);
        renderQa(data.items);
        qaStatus.textContent = `${data.items.length} questions ready. Click a question to reveal the answer.`;
    } catch (error) {
        console.error(error);
        qaStatus.textContent = error.message;
    } finally {
        qaGenerateBtn.disabled = false;
    }
}

// ========== EVENT LISTENERS ==========
subjectBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
        if (currentSubject === btn.dataset.subject) return;
        resetToWelcome();
        showInterviewPanel(btn.dataset.subject);
    });
});

startInterviewBtn.addEventListener("click", startInterview);

recordBtn.addEventListener("click", () => {
    if (isSpeaking || recordBtn.disabled) return;
    if (!mediaRecorder || mediaRecorder.state === "inactive") startRecording();
    else stopRecording();
});

submitBtn.addEventListener("click", submitAnswer);
endInterviewBtn.addEventListener("click", endInterview);
getFeedbackBtn.addEventListener("click", getFeedback);
newInterviewBtn.addEventListener("click", resetToWelcome);

docInputs.forEach((input) => input.addEventListener("change", () => uploadDocument(input)));
clearDocsBtn.addEventListener("click", clearDocuments);
qaOpenBtn.addEventListener("click", showQaPanel);
qaGenerateBtn.addEventListener("click", generateQa);
refreshDocuments();
