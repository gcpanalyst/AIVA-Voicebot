// WebSocket connection management
let ws;
const host = window.location.host || "127.0.0.1:8000";
const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
const socketUrl = `${protocol}//${host}/ws`;

// App states
let appState = "idle"; // "idle" | "listening" | "thinking" | "speaking"
let isSpeaking = false;
let isStreamFinished = false;
let currentTextBuffer = "";
let currentAssistantBubble = null;
let currentAssistantText = "";
let audioQueue = [];
let isPlayingAudioQueue = false;
let selectedVoiceName = "";

// Speech Recognition setup (Whisper STT with Web Audio API VAD)
let isListeningEnabled = false; // Tracks if user wants the system to be listening
let mediaRecorder = null;
let audioChunks = [];
let audioContext = null;
let analyser = null;
let micSource = null;
let silenceTimer = null;
let speechDetected = false;
let animationFrameId = null;

// DOM Elements
const connectionStatus = document.getElementById("connection-status");
const stateTag = document.getElementById("state-tag");
const statePrompt = document.getElementById("state-prompt");
const orb = document.getElementById("orb");
const orbIcon = document.getElementById("orb-icon");
const toggleMicBtn = document.getElementById("toggle-mic");
const clearBtn = document.getElementById("clear-btn");
const chatContainer = document.getElementById("chat-container");
const voiceSelect = document.getElementById("voice-select"); // Kept to avoid JS errors, though not needed for backend TTS
const wave = document.getElementById("wave");
const liveSubtitleContainer = document.getElementById("live-subtitle-container");
const liveSubtitle = document.getElementById("live-subtitle");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");

// -----------------------------------------------------------------
// INITIALIZATION
// -----------------------------------------------------------------

let audioUnlocked = false;

function unlockAudio() {
    if (audioUnlocked) return;
    const silentAudio = new Audio('data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA');
    silentAudio.play().then(() => {
        audioUnlocked = true;
        console.log("Audio unlocked successfully");
    }).catch(() => {
        console.log("Audio unlock pending...");
    });
}

function init() {
    setupWebSocket();
    setupSpeechRecognition();
    setupEventListeners();

    // Attempt to unlock audio on first interaction
    document.body.addEventListener('click', unlockAudio, { once: true });
    document.body.addEventListener('touchstart', unlockAudio, { once: true });
    document.body.addEventListener('keydown', unlockAudio, { once: true });
}

// -----------------------------------------------------------------
// WEBSOCKET MANAGEMENT
// -----------------------------------------------------------------

let activeAudio = null;
let typeInterval = null;
let currentTypeState = null;

function simulateTyping(text, duration) {
    if (!text) return;

    if (typeInterval) clearInterval(typeInterval);

    const chars = text.split('');
    const totalTime = duration && !isNaN(duration) && duration !== Infinity ? duration * 1000 : chars.length * 40;
    const timePerChar = (totalTime * 0.95) / chars.length;

    currentTypeState = {
        chars: chars,
        index: 0
    };

    typeInterval = setInterval(() => {
        if (currentTypeState.index < currentTypeState.chars.length) {
            appendAssistantChunk(currentTypeState.chars[currentTypeState.index]);
            currentTypeState.index++;
        } else {
            clearInterval(typeInterval);
            typeInterval = null;
            appendAssistantChunk(" ");
        }
    }, Math.max(15, timePerChar));
}

function playNextAudioChunk() {
    console.log("PLAY AUDIO");
    if (audioQueue.length === 0) {
        isPlayingAudioQueue = false;
        if (isStreamFinished) {
            finishSpeakingCycle();
        }
        return;
    }

    const chunk = audioQueue.shift();
    const b64Audio = typeof chunk === 'string' ? chunk : chunk.b64Audio;
    const format = typeof chunk === 'string' ? 'wav' : chunk.format;
    const text = typeof chunk === 'string' ? null : chunk.text;

    if (activeAudio) {
        try {
            activeAudio.pause();
        } catch (e) { }
    }

    const mimeType = format === "mp3" ? "audio/mpeg" : "audio/wav";
    const audioUrl = `data:${mimeType};base64,${b64Audio}`;
    activeAudio = new Audio(audioUrl);

    activeAudio.onended = () => {
        activeAudio = null;
        playNextAudioChunk();
    };

    activeAudio.onerror = (e) => {
        console.error("Audio playback error:", e);
        activeAudio = null;
        playNextAudioChunk();
    };

    activeAudio.onplay = () => {
        // Text is already appended as chunks arrive
    };

    activeAudio.play().catch(err => {
        console.error("Playback failed (likely autoplay policy):", err);
        activeAudio = null;
        playNextAudioChunk();
    });
}

function queueAudioChunk(b64Audio, format = "wav", text = null) {
    console.log("QUEUE AUDIO");
    audioQueue.push({ b64Audio, format, text });

    if (!isPlayingAudioQueue) {
        isPlayingAudioQueue = true;
        playNextAudioChunk();
    }
}

function setupWebSocket() {
    updateConnectionStatus("connecting");
    ws = new WebSocket(socketUrl);

    ws.onopen = () => {
        updateConnectionStatus("connected");
        setUIState("idle");
        enableControls(true);
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.type === "status") {
            if (data.status === "thinking") {
                setUIState("thinking");

                // Clear state from previous turns
                isStreamFinished = false;
                audioQueue = [];
                isPlayingAudioQueue = false;
                prepareAssistantBubble();
                currentAssistantText = "";
            }
        } else if (data.type === "transcription") {
            appendUserMessage(data.text);
        } else if (data.type === "chunk") {
            setUIState("speaking");
            appendAssistantChunk(data.text);
        } else if (data.type === "audio_chunk") {

            if (isListeningEnabled && !mediaRecorder) {
                startListening();   // keep mic alive while speaking
            }

            setUIState("speaking");
            queueAudioChunk(data.audio, data.format || "wav", data.text);
        } else if (data.type === "done") {
            if (data.source) {
                setAssistantSource(data.source);
            }
            isStreamFinished = true;
            if (audioQueue.length === 0 && !isPlayingAudioQueue) {
                finishSpeakingCycle();
            }
        } else if (data.type === "error") {
            setUIState("idle");
            appendSystemMessage("Error: " + data.text);
            if (isListeningEnabled) {
                setTimeout(startListening, 1000);
            }
        }
    };

    ws.onclose = (event) => {
        console.log("WebSocket connection closed", event);
        updateConnectionStatus("disconnected");
        enableControls(false);
        setUIState("idle");

        // Attempt reconnection with exponential backoff (simplified here to 3s)
        console.log("Attempting to reconnect in 3 seconds...");
        setTimeout(() => {
            if (ws.readyState === WebSocket.CLOSED) {
                setupWebSocket();
            }
        }, 3000);
    };

    ws.onerror = (err) => {
        console.error("WebSocket Error:", err);
    };
}

function updateConnectionStatus(status) {
    if (status === "connected") {
        connectionStatus.className = "flex items-center gap-2 px-3 py-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 text-emerald-400 text-xs font-medium transition-all duration-300";
        connectionStatus.innerHTML = '<span class="h-2 w-2 rounded-full bg-emerald-500"></span><span>Connected</span>';
    } else if (status === "connecting") {
        connectionStatus.className = "flex items-center gap-2 px-3 py-1.5 rounded-full bg-amber-500/10 border border-amber-500/20 text-amber-400 text-xs font-medium transition-all duration-300";
        connectionStatus.innerHTML = '<span class="h-2 w-2 rounded-full bg-amber-500 animate-pulse"></span><span>Connecting...</span>';
    } else {
        connectionStatus.className = "flex items-center gap-2 px-3 py-1.5 rounded-full bg-rose-500/10 border border-rose-500/20 text-rose-400 text-xs font-medium transition-all duration-300";
        connectionStatus.innerHTML = '<span class="h-2 w-2 rounded-full bg-rose-500"></span><span>Disconnected</span>';
    }
}

// -----------------------------------------------------------------
// SPEECH RECOGNITION (Now using MediaRecorder & Web Audio API VAD)
// -----------------------------------------------------------------

function setupSpeechRecognition() {
    // Check if browser supports getUserMedia
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        appendSystemMessage("Your browser does not support audio recording. Please use a modern browser like Google Chrome, Firefox, or Safari.");
    }
}

function stopMediaRecorderAndContext() {
    if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
    }
    if (animationFrameId) {
        cancelAnimationFrame(animationFrameId);
        animationFrameId = null;
    }
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        try {
            mediaRecorder.stop();
        } catch (e) { }
    }
    mediaRecorder = null;
    if (audioContext && audioContext.state !== "closed") {
        try {
            audioContext.close();
        } catch (e) { }
    }
    audioContext = null;
}

async function startListening() {
    if (!isListeningEnabled) return;

    // Stop any existing recording/context first
    stopMediaRecorderAndContext();

    setUIState("listening");
    audioChunks = [];
    speechDetected = false;

    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        let options = {};
        if (MediaRecorder.isTypeSupported('audio/webm')) {
            options = { mimeType: 'audio/webm' };
        } else if (MediaRecorder.isTypeSupported('audio/ogg')) {
            options = { mimeType: 'audio/ogg' };
        } else if (MediaRecorder.isTypeSupported('audio/mp4')) {
            options = { mimeType: 'audio/mp4' };
        }

        mediaRecorder = new MediaRecorder(stream, options);

        mediaRecorder.ondataavailable = (e) => {
            if (e.data && e.data.size > 0) {
                audioChunks.push(e.data);
            }
        };

        mediaRecorder.onstop = async () => {
            // Stop all tracks on the stream to release the mic
            stream.getTracks().forEach(track => track.stop());

            // Only send if we actually recorded something and we are still in a state where we want to process it
            if (audioChunks.length > 0 && isListeningEnabled) {
                const audioBlob = new Blob(audioChunks, { type: mediaRecorder.mimeType });
                await sendAudioBlobToServer(audioBlob);
            }
        };

        // Web Audio API VAD (Voice Activity Detection)
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        analyser = audioContext.createAnalyser();
        micSource = audioContext.createMediaStreamSource(stream);
        micSource.connect(analyser);

        analyser.fftSize = 512;
        const bufferLength = analyser.frequencyBinCount;
        const dataArray = new Uint8Array(bufferLength);

        const threshold = 30; // Volume threshold (0-255)
        const silenceDelay = 300; // 300 milliseconds of silence for faster response (was 450)

        mediaRecorder.start();

        function checkAudio() {
            if (!isListeningEnabled) {
                return;
            }

            analyser.getByteTimeDomainData(dataArray);
            let sum = 0;
            for (let i = 0; i < bufferLength; i++) {
                sum += dataArray[i];
            }
            let average = sum / bufferLength;
            let sumSquares = 0;

            for (let i = 0; i < bufferLength; i++) {
                const normalized = (dataArray[i] - 128) / 128;
                sumSquares += normalized * normalized;
            }

            const rms = Math.sqrt(sumSquares / bufferLength);

            if (rms > 0.03) {

                if (appState === "speaking") {
                    console.log("BARGE IN");

                    stopAllSpeech();

                    if (ws && ws.readyState === WebSocket.OPEN) {
                        ws.send(JSON.stringify({
                            type: "interrupt"
                        }));
                    }
                }

                if (!speechDetected) {
                    speechDetected = true;
                }
                if (silenceTimer) {
                    clearTimeout(silenceTimer);
                    silenceTimer = null;
                }
            } else if (speechDetected) {
                if (!silenceTimer) {
                    silenceTimer = setTimeout(() => {
                        console.log("Silence detected, completing turn...");
                        if (mediaRecorder && mediaRecorder.state !== "inactive") {
                            mediaRecorder.stop();
                        }
                    }, silenceDelay);
                }
            }

            animationFrameId = requestAnimationFrame(checkAudio);
        }

        animationFrameId = requestAnimationFrame(checkAudio);

    } catch (err) {
        console.error("Microphone access error:", err);
        appendSystemMessage("Microphone access denied or error: " + err.message);
        stopSystem();
    }
}

// -----------------------------------------------------------------
// UI UPDATES & ANIMATIONS
// -----------------------------------------------------------------

function finishSpeakingCycle() {
    setUIState("listening");
    if (isListeningEnabled) {
        startListening();
    } else {
        setUIState("idle");
    }
}

function stopAllSpeech() {
    if (activeAudio) {
        try {
            activeAudio.pause();
        } catch (e) { }
        activeAudio = null;
    }
    isSpeaking = false;
    currentTextBuffer = "";

    // Clear backend streaming audio queue states
    audioQueue = [];
    isPlayingAudioQueue = false;
}

// -----------------------------------------------------------------
// FLOW & BUSINESS LOGIC
// -----------------------------------------------------------------

async function sendTextToServer(text) {
    if (!text.trim()) return;

    // Explicitly try unlocking audio when they send text
    unlockAudio();

    stopMediaRecorderAndContext();
    stopAllSpeech();
    isStreamFinished = false;

    // Remove welcome message and append user text locally
    const welcomeMsg = document.getElementById("welcome-msg");
    if (welcomeMsg) welcomeMsg.remove();
    appendUserMessage(text);

    setUIState("thinking");

    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({
            type: "text",
            text: text,
            voice: selectedVoiceName
        }));
    } else {
        console.error("WebSocket is not open. Cannot send text.");
        setUIState("idle");
        appendSystemMessage("Connection error. Please try again.");
    }
}

async function sendAudioBlobToServer(audioBlob) {
    stopMediaRecorderAndContext();
    stopAllSpeech(); // Cancel any delayed speech

    // Reset states for stream
    isStreamFinished = false;

    setUIState("thinking");

    // Convert blob to base64
    const reader = new FileReader();
    reader.readAsDataURL(audioBlob);
    reader.onloadend = () => {
        const base64Data = reader.result.split(',')[1];
        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({
                type: "audio",
                audio: base64Data,
                voice: selectedVoiceName
            }));
        } else {
            console.error("WebSocket is not open. Cannot send audio.");
            setUIState("idle");
            appendSystemMessage("Connection error. Please try again.");
        }
    };
}

function startSystem() {
    isListeningEnabled = true;
    stopAllSpeech();
    startListening();
    toggleMicBtn.className = "flex-1 py-4 px-6 rounded-2xl bg-gradient-to-r from-rose-600 to-pink-600 hover:from-rose-500 hover:to-pink-500 font-bold text-sm text-white flex items-center justify-center gap-3 shadow-[0_10px_25px_-5px_rgba(225,29,72,0.5)] active:scale-95 transition-all duration-200 group/btn";
    toggleMicBtn.innerHTML = '<i class="fa-solid fa-microphone-slash group-hover/btn:animate-pulse"></i><span class="tracking-wide">Stop Assistant</span>';
}

function stopSystem() {
    isListeningEnabled = false;
    stopMediaRecorderAndContext();
    stopAllSpeech();
    setUIState("idle");
    toggleMicBtn.className = "flex-1 py-4 px-6 rounded-2xl bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 font-bold text-sm text-white flex items-center justify-center gap-3 shadow-[0_10px_25px_-5px_rgba(167,139,250,0.5)] active:scale-95 transition-all duration-200 disabled:opacity-50 group/btn";
    toggleMicBtn.innerHTML = '<i class="fa-solid fa-microphone group-hover/btn:animate-pulse"></i><span class="tracking-wide">Start Listening</span>';
}

// -----------------------------------------------------------------
// EVENT LISTENERS
// -----------------------------------------------------------------

function setupEventListeners() {
    toggleMicBtn.onclick = () => {
        if (isListeningEnabled) {
            stopSystem();
        } else {
            startSystem();
        }
    };

    orb.onclick = () => {
        if (isListeningEnabled) {
            stopSystem();
        } else {
            startSystem();
        }
    };

    clearBtn.onclick = () => {
        stopAllSpeech();
        chatContainer.innerHTML = `
            <div id="welcome-msg" class="flex gap-4 p-6 rounded-3xl bg-gradient-to-br from-gray-900/80 to-gray-800/40 border border-gray-700/50 shadow-lg backdrop-blur-md relative overflow-hidden group/card">
                <div class="absolute top-0 left-0 w-1 h-full bg-gradient-to-b from-violet-500 to-fuchsia-500"></div>
                <div class="h-12 w-12 rounded-2xl bg-gradient-to-br from-violet-500/20 to-fuchsia-500/20 flex items-center justify-center text-fuchsia-400 shrink-0 border border-fuchsia-500/20 shadow-inner group-hover/card:scale-110 transition-transform duration-300">
                    <i class="fa-solid fa-wand-magic-sparkles text-lg"></i>
                </div>
                <div class="space-y-2">
                    <h3 class="text-base font-bold text-white tracking-wide">Meet SHREY-AVA</h3>
                    <p class="text-sm text-gray-400 leading-relaxed font-medium">
                        SHREY-AVA is a sub-second latency voice companion powered by Gemini 3.5 Flash. Click the microphone, allow access, and experience instant conversations.
                    </p>
                </div>
            </div>
        `;
    };

    voiceSelect.onchange = (e) => {
        selectedVoiceName = e.target.value;
        localStorage.setItem("SHREY-AVA-preferred-voice", selectedVoiceName);
    };

    if (chatForm && chatInput) {
        // Prevent default submission and explicitly handle text logic
        chatForm.addEventListener("submit", (e) => {
            e.preventDefault();
            const text = chatInput.value.trim();
            if (text) {
                sendTextToServer(text);
                chatInput.value = "";
            }
        });

        // Also handle pressing Enter purely explicitly, just in case mobile keyboards cause issues
        chatInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
                e.preventDefault();
                const text = chatInput.value.trim();
                if (text) {
                    sendTextToServer(text);
                    chatInput.value = "";
                }
            }
        });
    }
}

function enableControls(enabled) {
    toggleMicBtn.disabled = !enabled;
    orb.parentElement.disabled = !enabled;
    if (chatInput) chatInput.disabled = !enabled;
    const chatSubmit = document.getElementById("chat-submit");
    if (chatSubmit) chatSubmit.disabled = !enabled;
}

// -----------------------------------------------------------------
// UI UPDATE METHODS
// -----------------------------------------------------------------

function setUIState(state) {
    appState = state;
    orb.className = "voice-orb " + state + " flex items-center justify-center cursor-pointer";

    // Remove welcome message on activity
    const welcomeMsg = document.getElementById("welcome-msg");
    if (welcomeMsg && state !== "idle") {
        welcomeMsg.remove();
    }

    if (state === "idle") {
        stateTag.textContent = "SHREY-AVA Idle";
        stateTag.className = "text-[10px] font-bold uppercase tracking-[0.2em] px-4 py-1.5 rounded-full bg-gray-900/80 text-violet-300 border border-violet-500/20 shadow-[0_0_15px_rgba(139,92,246,0.15)] backdrop-blur-sm transition-all duration-300";
        statePrompt.textContent = "Tap orb or button to start";
        orbIcon.className = "fa-solid fa-microphone text-3xl text-white opacity-80 group-hover:opacity-100 transition-opacity";
        wave.className = "wave-container mb-2 invisible";
    } else if (state === "listening") {
        stateTag.textContent = "Listening";
        stateTag.className = "text-[10px] font-bold uppercase tracking-[0.2em] px-4 py-1.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20 shadow-[0_0_15px_rgba(16,185,129,0.15)] backdrop-blur-sm transition-all duration-300";
        statePrompt.textContent = "Speak now, I'm listening...";
        orbIcon.className = "fa-solid fa-waveform text-3xl text-white animate-pulse shadow-[0_0_15px_rgba(255,255,255,0.5)] rounded-full";
        wave.className = "wave-container mb-2 listening";
    } else if (state === "thinking") {
        stateTag.textContent = "Thinking";
        stateTag.className = "text-[10px] font-bold uppercase tracking-[0.2em] px-4 py-1.5 rounded-full bg-fuchsia-500/10 text-fuchsia-400 border border-fuchsia-500/20 shadow-[0_0_15px_rgba(217,70,239,0.15)] backdrop-blur-sm transition-all duration-300";
        statePrompt.textContent = "Processing speech...";
        orbIcon.className = "fa-solid fa-circle-notch text-3xl text-white animate-spin";
        wave.className = "wave-container mb-2 invisible";
    } else if (state === "speaking") {
        stateTag.textContent = "Speaking";
        stateTag.className = "text-[10px] font-bold uppercase tracking-[0.2em] px-4 py-1.5 rounded-full bg-blue-500/10 text-blue-400 border border-blue-500/20 shadow-[0_0_15px_rgba(59,130,246,0.15)] backdrop-blur-sm transition-all duration-300";
        statePrompt.textContent = "Replying...";
        orbIcon.className = "fa-solid fa-volume-high text-3xl text-white animate-pulse";
        wave.className = "wave-container mb-2 speaking";
    }
}

function showLiveCaption(text) {
    liveSubtitleContainer.classList.remove("hidden");
    liveSubtitle.textContent = `"${text}"`;
}

function hideLiveCaption() {
    liveSubtitleContainer.classList.add("hidden");
}

function appendUserMessage(text) {
    const bubble = document.createElement("div");
    bubble.className = "flex justify-end gap-3 max-w-full animate-fade-in";
    bubble.innerHTML = `
        <div class="flex flex-col items-end max-w-[85%]">
            <span class="text-[10px] text-violet-400/80 mb-1 font-bold pr-1 uppercase tracking-widest">You</span>
            <div class="px-5 py-3.5 rounded-[1.25rem] bg-gradient-to-tr from-violet-600 to-fuchsia-600 text-sm font-medium text-white shadow-[0_5px_15px_-3px_rgba(167,139,250,0.3)] rounded-tr-sm border border-fuchsia-400/20 backdrop-blur-sm">
                ${escapeHTML(text)}
            </div>
        </div>
    `;
    chatContainer.appendChild(bubble);
    scrollToBottom();
}

function prepareAssistantBubble() {
    currentAssistantText = "";
    currentAssistantBubble = document.createElement("div");
    currentAssistantBubble.className = "flex gap-3 max-w-full animate-fade-in";
    currentAssistantBubble.innerHTML = `
        <div class="h-10 w-10 rounded-2xl bg-gradient-to-br from-violet-500/20 to-fuchsia-500/20 flex items-center justify-center text-fuchsia-400 shrink-0 border border-fuchsia-500/30 shadow-inner mt-4 group">
            <i class="fa-solid fa-wand-magic-sparkles text-sm group-hover:scale-110 transition-transform"></i>
        </div>
        <div class="flex flex-col max-w-[85%]">
            <span class="text-[10px] text-fuchsia-400/80 mb-1 font-bold pl-1 uppercase tracking-widest">SHREY-AVA</span>
            <div id="latest-assistant-source" class="hidden mb-3 inline-flex items-center gap-2 rounded-full border border-slate-700/70 bg-slate-950/60 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.18em] text-slate-300 shadow-[0_4px_20px_rgba(15,23,42,0.25)] backdrop-blur-sm"></div>
            <div id="latest-assistant-response" class="px-5 py-4 rounded-[1.25rem] bg-gray-900/80 border border-gray-700/50 text-sm text-gray-200 rounded-tl-sm font-medium leading-relaxed backdrop-blur-md shadow-inner">
                <span class="flex items-center gap-2 text-violet-400">
                    <i class="fa-solid fa-circle-notch animate-spin text-fuchsia-400"></i>
                    Thinking...
                </span>
            </div>
        </div>
    `;
    chatContainer.appendChild(currentAssistantBubble);
    scrollToBottom();
}

function appendAssistantChunk(textChunk) {
    if (!currentAssistantBubble) return;

    currentAssistantText += textChunk;
    const responseBox = currentAssistantBubble.querySelector("#latest-assistant-response");
    if (responseBox) {
        responseBox.innerHTML = escapeHTML(currentAssistantText);
    }
    scrollToBottom();
}

function setAssistantSource(source) {
    const sourceBadge = currentAssistantBubble?.querySelector("#latest-assistant-source");
    if (!sourceBadge) return;

    const labelMap = {
        web: "🌐 Web Search (DDGS)",
        kb: "🗄️ Datastore",
        none: "🧠 Model Knowledge"
    };

    const label = labelMap[source] || source;
    sourceBadge.textContent = label;
    sourceBadge.classList.remove("hidden");
}

function appendSystemMessage(text) {
    const bubble = document.createElement("div");
    bubble.className = "mx-auto text-center py-2 px-4 rounded-xl bg-gray-900/50 border border-gray-800/80 max-w-md";
    bubble.innerHTML = `
        <span class="text-xs text-rose-400 font-semibold flex items-center justify-center gap-2">
            <i class="fa-solid fa-triangle-exclamation"></i>
            ${escapeHTML(text)}
        </span>
    `;
    chatContainer.appendChild(bubble);
    scrollToBottom();
}

function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function escapeHTML(str) {
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");
}

// Bootstrap
window.onload = init;