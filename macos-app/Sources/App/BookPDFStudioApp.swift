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
        .windowToolbarStyle(.unified(showsTitle: true))
    }
}
