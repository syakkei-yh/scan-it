import SwiftUI
import AppKit

@main
struct BookPDFStudioApp: App {
    @StateObject private var appState = AppState()
    @State private var workspaceMounted = false
    @State private var showLaunchOverlay = true

    var body: some Scene {
        WindowGroup {
            ZStack {
                if workspaceMounted {
                    MainContentView()
                        .environmentObject(appState)
                        .task {
                            await appState.commitPrefetchedBoot()
                        }
                } else {
                    Color.clear
                }

                if showLaunchOverlay {
                    LaunchSplashView(
                        onMotionSettled: {
                            workspaceMounted = true
                        },
                        onFinished: {
                            workspaceMounted = true
                            showLaunchOverlay = false
                        }
                    )
                    .zIndex(100)
                }
            }
            .frame(minWidth: 1020, minHeight: 640)
            .task {
                // Start Python IPC server & JSON fetch silently in background without touching @Published state
                await appState.prefetchBoot()
            }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.willTerminateNotification)) { _ in
                appState.shutdown()
            }
        }
        .windowStyle(.automatic)
        .windowToolbarStyle(.unified(showsTitle: false))
        .commands {
            CommandGroup(replacing: .newItem) {
                Button("写真を取り込んで新規作成…") {
                    appState.openPhotoPicker()
                }
                .keyboardShortcut("i", modifiers: [.command])
                .disabled(appState.isBusy)

                Divider()

                Button("PDF / テキストを書き出し…") {
                    appState.showExportSheet = true
                }
                .keyboardShortcut("e", modifiers: [.command])
                .disabled(appState.isBusy || appState.pages.isEmpty)
            }

            CommandGroup(after: .sidebar) {
                Button(appState.isInspectorPresented ? "検品パネルを隠す" : "検品パネルを表示") {
                    appState.isInspectorPresented.toggle()
                }
                .keyboardShortcut("i", modifiers: [.command, .option])

                if !appState.pages.isEmpty {
                    Toggle("要確認ページのみ表示", isOn: $appState.onlyNeedsReview)
                }
            }

            CommandGroup(replacing: .help) {
                Button("Scan It! の使い方ガイド") {
                    appState.showHelpGuide = true
                }
            }
        }
    }
}
