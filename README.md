<p align="center"><img src="docs/screenshots/app-icon.png" alt="OpenPlaud App Icon" width="128" /></p>

<h1 align="center">OpenPlaud</h1>

<p align="center">
  Local-first, offline voice note recorder, triple-engine English transcriber, spectrogram editor, and on-device AI transcript polisher for iPhone (iOS 26+) and Windows.
</p>

<p align="center">
  <a href="https://github.com/micahamd/OpenPlaud/releases/latest"><img src="https://img.shields.io/github/v/release/micahamd/OpenPlaud?label=Release" alt="Latest Release" /></a>
  <img src="https://img.shields.io/badge/iOS-26%2B%20(Swift%20%2F%20Capacitor%208)-000000?logo=apple&logoColor=white" alt="iOS 26+" />
  <img src="https://img.shields.io/badge/Windows-Python%203.12%20%2F%20React-0078D4?logo=windows&logoColor=white" alt="Windows" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License" /></a>
  <a href="https://github.com/micahamd/OpenPlaud/actions/workflows/build_ios_ipa.yml"><img src="https://github.com/micahamd/OpenPlaud/actions/workflows/build_ios_ipa.yml/badge.svg" alt="Build iOS Unsigned IPA" /></a>
</p>

---

## Why OpenPlaud

OpenPlaud is an open-source, hardware-free alternative to subscription AI note takers. There is no proprietary pendant to carry, no cloud storage account required, and no audio uploaded anywhere unless you explicitly select a desktop cloud provider.

Audio recording, background recovery, speech-to-text, spectrogram generation, splitting/stitching, and transcript polishing runs completely offline on iPhone (iOS 26+) and locally on Windows (see 'Windows_dev' branch).

## Screenshots

### Desktop Reading-First Workspace (Light Theme)
![OpenPlaud Desktop Workspace](docs/screenshots/desktop-workspace.png)
*Reading-first workspace with audio scrubber, polished transcript, and floating "Polish with AI" control.*

### Bidirectional Spectrogram & Word-Level Split Editor
![OpenPlaud Desktop Spectrogram Split](docs/screenshots/desktop-spectrogram-split.png)
*64-bin Log-Mel spectrogram and word-level cut markers with Smart Snap and low-confidence underlines.*

### Dark Theme Diff & Semantic Entity Diff Guard
![OpenPlaud Desktop Dark Diff](docs/screenshots/desktop-dark-diff.png)
*Dark theme word diff showing the auto-discarded audio status bar and Semantic Entity Diff Guard (`Verify number` / `Verify negation` with one-tap Restore Raw).*

### Mobile Interface (iPhone)
<table>
  <tr>
    <td align="center" valign="top">
      <img src="docs/screenshots/mobile-library-dock.png" alt="Mobile Library and Recording Dock" width="260" /><br />
      <sub><b>Mobile Library &amp; Centered 68 px Recording Dock</b></sub>
    </td>
    <td align="center" valign="top">
      <img src="docs/screenshots/mobile-export.png" alt="Plaintext Export and SMTP Dispatch Modal" width="260" /><br />
      <sub><b>Plaintext Export &amp; SMTP Dispatch Modal</b></sub>
    </td>
  </tr>
</table>

## Key Features

- **One-Handed Mobile Recording Dock:** Centered Record/Stop dock with Pause/Resume that stays docked across live transcription on mobile, with enlarged touch-friendly header and action buttons and a locked iOS WKWebView zoom scale (preventing input-focus auto-zoom while preserving native scrolling).
- **Screen-Off & Background Recording on iOS:** Built-in `AVAudioSession` recovery for interruptions, route changes, engine resets, stall watchdog monitoring, and `completeUntilFirstUserAuthentication` file protection for active `.wav` captures.
- **Continuous Recording Auto-Chunking:** Defaults to 8-minute chunks (configurable: Off / 5 min / 8 min / 10 min), automatically saving sequential `(Part 1)`, `(Part 2)` notes without dropping audio and resetting the `LiveSpeechSession` rollover on chunk boundaries so multi-hour sessions do not accumulate unbounded live-preview memory.
- **App-Specific Bluetooth Microphone Toggle:** Default OFF uses the built-in iPhone microphone in `.measurement` mode; toggling ON routes through Bluetooth HFP / iOS 26 high-quality Bluetooth capture regardless of global iOS routing.
- **Single Continuous Transcripts:** Long pauses stay inside one continuous editable transcript without fragmented time-marker breaks while retaining word-level millisecond timestamps for precise splitting.
- **Opt-In 30-Second Rolling RAM Privacy Buffer:** Keeps the most recent 30 seconds in volatile memory only until you tap **Save 30s**.
- **iPhone Action Button Support:** Native `AppIntents` shortcuts for **Toggle OpenPlaud Recording** and **Save Last 30 Seconds in OpenPlaud**.
- **Triple Offline English Speech-to-Text (iOS 26+):** Choose Apple `SpeechAnalyzer` (`SpeechTranscriber`, 0 MB overhead), Apple `DictationTranscriber` (supports offline Personal Dictionary biasing), or pure-Swift Accelerate `Earlybird-29M` (17 MB on-demand download). Optional **Hybrid Uncertainty Cross-Check** re-checks `< 70%` Earlybird confidence spans with Apple `SpeechAnalyzer` before discarding audio.
- **Non-Destructive "Polish with AI":**
  - **iOS Apple `FoundationModels` (~3B on-device):** Configured in permissive text-editing mode (`permissiveContentTransformations`) with plain-text output and a safety refusal guard.
  - **iOS On-Device Local GGUF (`llama.cpp` `b13707` Metal):** Direct public Ollama Registry v2 downloads (no Ollama account or token required; one-tap preset `maternion/spark-x2.5-heretic:4b`, 2.60 GB Q4_K_M), custom Ollama tags, direct HTTPS `.gguf` URLs, resumable downloads with streaming SHA-256 verification and iCloud backup exclusion, iOS Files import, and USB File Sharing (`OpenPlaud/models/gguf`).
  - **Dynamic Single-Pass Context Window:** Scales dynamically from 2,048 to 16,384 tokens (`swa_full = false`, `Q8_0` KV cache) to polish notes up to ~5,500 words holistically in a single pass (5,000-word safety chunker only for longer stitched notes); lazy-loaded on Polish and unloaded immediately afterward so 0 MB is held while recording or idle.
  - **Optional Thinking Mode Toggle:** Default OFF for Direct Mode; ON enforces a 512-token thinking budget on iOS and automatically strips `<think>...</think>` blocks on both iOS and Windows Ollama.
  - **Offline Personal Dictionary:** Up to 100 custom terms, names, or acronyms shared across Apple Dictation biasing and AI polishing on iOS and Windows.
  - **Safety & Auditability:** Also supports Google Antigravity, Ollama, or Deterministic Stubs on Windows. Preserves immutable raw transcripts alongside manual edits, revision history, an 85% retention guardrail, and the **Semantic Entity Diff Guard** (flags altered numbers, negations, and technical identifiers with one-tap **Restore Raw**).
- **Bidirectional Word + 64-Bin Log-Mel Spectrogram (`OPSP v1`):** Split and smart-stitch notes precisely by word or spectrogram region—even after the raw `.wav` audio has been discarded. Includes **Select All / Deselect All** chronological stitch selection, automatic preservation of source recording titles inside square brackets (`[Title]`) across raw text, revisions, exports, and AI polishing, sequential `split_#:` naming, and one-tap auto-select-all title renaming.
- **Auto-Discard Audio Policy (Default ON):** Permanently deletes raw `.wav` files after transcription and spectrogram generation while retaining the transcript and spectrogram. An irreversible bulk prune is also available from Library Refresh.
- **Plaintext-Only Export:** One-click Copy, `.txt` download / native iOS Share Sheet, and custom SMTP email dispatch. SMTP passwords are stored exclusively in the iOS Keychain (iPhone) or `.env` (Windows).

## Installing on iPhone (Free Apple ID Sideloading Guide)

Publishing an app to the Apple App Store or TestFlight requires a USD 99/year Apple Developer Program membership. To keep OpenPlaud free and open source, GitHub Actions (`macos-26`) compiles and unit-tests an unsigned `.ipa` directly from public source so anyone can sideload it using a free Apple ID.

### Requirements

| Requirement | Details |
| --- | --- |
| iPhone | Running **iOS 26+** (iPhone 15 Pro / 16 series or newer recommended for Apple Intelligence `FoundationModels`) |
| Apple Account | A free Apple ID (no paid Developer Program needed) |
| Computer | Windows PC or Mac with a USB cable |
| Storage | ~100 MB free space (~2.7 GB recommended if downloading a 4B local GGUF model such as `maternion/spark-x2.5-heretic:4b`) |

### Step 1: Download the Unsigned IPA

Download `OpenPlaud-unsigned.ipa` from the [Latest Release](https://github.com/micahamd/OpenPlaud/releases/latest) page (or fork this repository and run **Actions** -> **Build iOS Unsigned IPA** to build your own artifact).

### Step 2: Install via Sideloadly (Windows & macOS)

1. Install Sideloadly from [sideloadly.io](https://sideloadly.io/). On Windows, install the Apple-distributed desktop **iTunes** and **iCloud** installers (not the Microsoft Store editions) if prompted.
2. Connect your iPhone over USB and tap **Trust This Computer** if prompted.
3. Open Sideloadly, select your iPhone in the **iDevice** dropdown, and drag `OpenPlaud-unsigned.ipa` into the **IPA** slot.
4. Enter your free Apple ID email (used locally for signing only). Leave **Use automatic bundle ID** checked (`com.micahamd.openplaud`). Optionally check **Enable File Sharing** if you want to copy `.gguf` models directly into `OpenPlaud/models/gguf` over USB. Leave all other modification checkboxes unchecked.
5. Click **Start** and complete Apple ID sign-in and two-factor verification.

*Note: AltStore and SideStore also work if you prefer wireless re-signing.*

### Step 3: Enable Developer Mode & Trust Certificate on iPhone

1. Go to **Settings** -> **Privacy & Security** -> **Developer Mode** -> **ON** (reboot when prompted).
2. Go to **Settings** -> **General** -> **VPN & Device Management** -> **Developer App** (your Apple ID) -> **Trust**.

### Step 4: First-Launch Setup

1. Grant **Microphone** and **Speech Recognition** permissions when prompted.
2. Open OpenPlaud **Settings** -> prepare Apple `SpeechAnalyzer`, `Apple Dictation`, and/or optional `Earlybird-29M` (17 MB).
3. Choose Apple Intelligence (`FoundationModels`, enabled in **iOS Settings** -> **Apple Intelligence & Siri**) or **Local GGUF Model (On-Device)** (one-tap download of `maternion/spark-x2.5-heretic:4b`, custom Ollama tag / HTTPS URL, or Files import). Optionally add custom terms to the offline **Personal Dictionary**.
4. *Optional Action Button binding:* **iOS Settings** -> **Action Button** -> **Shortcut** -> **OpenPlaud** -> **Toggle OpenPlaud Recording**.
5. *Optional custom SMTP email export:* Configure host, port, username, sender, default recipient, and password in OpenPlaud **Settings** (the password is saved strictly in the iOS Keychain).

### Step 5: Updating Without Losing Data & 7-Day Refresh

- Free Apple ID signing certificates expire every **7 days**.
- **Do NOT delete OpenPlaud** before updating or re-signing. Sideload the new `.ipa` using the exact same Apple ID with **Use automatic bundle ID** checked; iOS performs an in-place upgrade that keeps your entire SQLite database, transcripts, spectrograms, settings, Keychain SMTP password, and installed `.gguf` models in `OpenPlaud/models/gguf` intact.
- *Tip:* Sideloadly supports automatic Wi-Fi refresh when your iPhone and PC share the same local network.

## Running Locally on Windows

### Prerequisites

- **Python 3.12** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js 20+**
- **FFmpeg** (`ffmpeg` on `PATH` or installed at `C:\ffmpeg\bin\ffmpeg.exe`)

### Setup & Launch

```powershell
git clone https://github.com/micahamd/OpenPlaud.git
cd OpenPlaud
uv sync

cd frontend
npm ci
npm run build
cd ..

# Optional: copy .env.example to .env and set SMTP_PASSWORD (or custom DATA_DIR)
Copy-Item .env.example .env

.\run_openplaud.ps1
```

Once launched, OpenPlaud serves at `http://127.0.0.1:8765`. Use `.\run_openplaud.ps1 -RebuildFrontend` whenever you want to rebuild the frontend bundle before launching.

### Optional Desktop Providers

- **Local Earlybird-29M (CPU default):** Runs locally via ONNX Runtime + Silero VAD with no cloud dependency.
- **Local Ollama:** Point Settings to your local Ollama server (defaults to `http://127.0.0.1:11434`) and select an installed model for offline transcript polishing. Includes built-in support for reasoning/thinking models such as `maternion/spark-x2.5-heretic:4b`, with an optional **Thinking Mode** toggle (default OFF) and automatic `<think>...</think>` stripping before JSON parsing.
- **Google Antigravity CLI (`agy`):** Optional desktop provider for ASR or transcript polishing when `agy` is installed and configured locally.

## Building the iOS IPA Yourself

Anyone can build and verify their own unsigned `.ipa` without a paid Apple Developer account:

1. Fork this repository on GitHub.
2. Open the **Actions** tab and enable workflows.
3. Run **Build iOS Unsigned IPA** (`.github/workflows/build_ios_ipa.yml`) on `macos-26` (Xcode 26).
4. The workflow builds and lints the React frontend, integrates the cached SHA-256-verified `llama.cpp` `b13707` XCFramework, syncs Capacitor iOS, runs the **20/20 Swift XCTest suite** on an iOS Simulator, compiles the unsigned Release `iphoneos` build with `llama.framework` embedded and symbol verification (`nm`), and packages `OpenPlaud-unsigned.ipa` (~7.1 MB).
5. Download the `OpenPlaud-unsigned-ipa` artifact from the completed workflow run and sideload it using the guide above.

## Repository Layout & Branches

### Branches

- `ios_dev`: Active unified branch (iOS 26+ Capacitor 8 SPM shell, native Swift plugin, Windows backend/frontend, and GitHub Actions CI).
- `Windows_dev`: Clean Windows desktop baseline (plus documentation).

### Directory Map

```text
OpenPlaud/
├── backend/                  # FastAPI server, SQLite storage, audio/VAD, ASR, spectrogram, export
│   ├── app/                  # Application modules and API routes
│   ├── scripts/              # Utility scripts
│   ├── tests/                # Backend 45-test pytest suite
│   └── vendor/               # Vendored dependencies
├── frontend/
│   ├── src/                  # React 19 + TypeScript + Vite UI shared across Windows and iOS
│   └── native-plugin/        # SwiftPM Capacitor 8 native iOS plugin (audio, ASR, FoundationModels, LocalGGUFModelManager, LocalGGUFRefinementProvider, Keychain, Intents)
├── docs/screenshots/         # README screenshots and app icon
├── .github/workflows/        # GitHub Actions CI (build_ios_ipa.yml)
├── .env.example              # Safe template for optional Windows SMTP password and DATA_DIR
├── run_openplaud.ps1         # Windows launcher script
├── pyproject.toml            # Python project metadata and dependencies
└── LICENSE                   # MIT License
```

## License & Credits

Released under the [MIT License](LICENSE).

OpenPlaud builds on and credits:

- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT)
- [`sahilmahendrakar/Earlybird-29M`](https://github.com/sahilmahendrakar/Earlybird-29M) (MIT)
- Useful Sensors Moonshine architecture (MIT)
- Silero VAD (MIT)
- Capacitor
- FastAPI
- React
- Vite
- Apple `SpeechAnalyzer` & `FoundationModels`
