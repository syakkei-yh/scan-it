# Scan It!

スマートフォンで撮影した書籍写真（HEIC / JPEG / PNG）を、**3D湾曲補正・背景純白化・高精度日本語OCR**にかけて、しおり付き検索可能PDFとMarkdownを自動生成するデスクトップアプリです。

*Convert phone photos of books into clean, flat, searchable Japanese PDFs and Markdown — with 3D page dewarping, ScanSnap-style tone whitening, and NDLOCR-Lite ver.2 (plus Apple Vision hybrid fusion on macOS).*

---

## ダウンロード / Download

最新のリリースページから、お使いのOSに合ったファイルを選んでダウンロードしてください。

👉 **[最新リリースを開く（macOS / Windows）](https://github.com/syakkei-yh/scan-it/releases/latest)**

| OS | ファイル | 動作環境 |
| :--- | :--- | :--- |
| **macOS (Apple Silicon)** | `ScanIt-macOS-arm64.dmg` | macOS 14.0 以降（M1 / M2 / M3 / M4） |
| **Windows (64-bit)** | `ScanIt-Windows-x64.zip` | Windows 10 / 11（64-bit, Edge WebView2） |

Pythonなどの事前インストールは不要です。

---

## 初回起動ガイド（インストール手順）

本アプリは個人開発のオープンソースアプリのため、市販の有料署名証明書を付与していません。初回起動時のみOSの警告が出ますが、以下の手順で安全に起動できます。

### macOS の場合
1. `ScanIt-macOS-arm64.dmg` を開き、`Scan It!.app` を `Applications` フォルダにドラッグします。
2. ターミナルで以下のコマンドを1回だけ実行してから、通常通り起動してください：
   ```bash
   xattr -cr "/Applications/Scan It!.app"
   ```
   （または右クリック →「開く」を選択し、「開く」を押してください）

### Windows の場合
1. `ScanIt-Windows-x64.zip` を任意のフォルダ（例: `C:\Apps\ScanIt`）にすべて展開します。
2. 展開したフォルダ内の `ScanIt.exe` をダブルクリックします。
3. 「Windows によって PC が保護されました」と表示されたら、**「詳細情報」→「実行」** をクリックしてください。

> **初回実行時のモデル自動ダウンロードについて**
> - 初回の自動湾曲補正時に `UVDoc` モデル（Hugging Face Hub）、初回OCR実行時に `NDLOCR-Lite ver.2` モデル（約177 MB）が自動でダウンロードされ、ローカルにキャッシュされます。2回目以降は完全オフラインで高速動作します。

---

## 主な機能

- **自然な3D湾曲・台形補正** — UVDocによる紙面推定と、文字の引きつれ・歪みを抑えたC¹非対称カーブ補正。6点カーブエディタで手動微調整も可能。
- **ScanSnap風の背景純白化** — 黄ばみ・影・裏写りを除去しつつ、図版ページのみ自動でカラー判定して8-bitアンチエイリアス文字を保持。
- **最高精度の日本語OCR**
  - **macOS**: Apple Vision（macOS 26 `VNRecognizeDocumentsRequest`）+ **NDLOCR-Lite ver.2** + **TableCenterNet** のハイブリッド統合。
  - **Windows**: **NDLOCR-Lite ver.2**（縦書き・ルビ除外・旧字体・縦中横・表構造のGFM Markdown化対応）。
  - 異体字包摂（旧字体→新字体正規化）オプションも搭載。
- **しおり付き検索可能PDF & Markdown出力** — 縦書き右綴じ（`/Direction /R2L`）、自動目次（PDF Outlines）、GFM表付き `.md` 同時書き出し。
- **iPhoneの `.HEIC` 写真に標準対応** — macOS（Quartz）および Windows（`pillow-heif`）でそのまま読み込み可能。

---

## 開発・ソースからのビルド

### macOS
```bash
python3 -m pip install -r packaging/requirements-core.txt -r packaging/requirements-macos.txt
python3 -m pip install --no-deps ndlocr-lite==2.0.0
bash packaging/build_macos.sh
```

### Windows (PowerShell)
```powershell
python -m pip install -r packaging/requirements-core.txt -r packaging/requirements-windows.txt
python -m pip install --no-deps ndlocr-lite==2.0.0
pyinstaller --noconfirm packaging/scan_it_windows.spec
```

> **注意**: `ndlocr-lite` は必ず `--no-deps` でインストールしてください。通常インストールすると `onnxruntime==1.23.2` が入ってしまい、`TableCenterNet` の `DeformConv` が動作しません（`onnxruntime>=1.25` が必要です）。

---

## ライセンス & クレジット

- **Scan It!** ソースコード: [MIT License](LICENSE)
- サードパーティ・モデルライセンス（NDLOCR-Lite CC BY 4.0 等）: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
