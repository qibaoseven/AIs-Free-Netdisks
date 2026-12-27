import UIKit

final class SceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?
    private var host: IOSWebCloudHost?
    private var server: LocalControlServer?

    func scene(
        _ scene: UIScene,
        willConnectTo session: UISceneSession,
        options connectionOptions: UIScene.ConnectionOptions
    ) {
        guard let windowScene = scene as? UIWindowScene else { return }

        let cfg = HostConfig.load()
        let host = IOSWebCloudHost(config: cfg, windowScene: windowScene)
        self.host = host
        self.window = host.window

        do {
            let server = try LocalControlServer(
                port: cfg.port,
                authToken: cfg.token,
                bindHost: cfg.bindHost,
                host: host
            )
            server.start()
            self.server = server
            host.setBoundPort(server.port)

            let ready: [String: Any] = [
                "ready": true,
                "port": Int(server.port),
                "pid": Int(ProcessInfo.processInfo.processIdentifier),
                "token": cfg.token,
                "windowMode": cfg.mode,
                "platform": "ios",
            ]
            if let data = try? JSONSerialization.data(withJSONObject: ready, options: [.sortedKeys]),
               let line = String(data: data, encoding: .utf8) {
                NSLog("[m7a-ios-host] READY %@", line)
                print(line)
            }
        } catch {
            NSLog("[m7a-ios-host] ERROR: failed to bind HTTP server: %@", String(describing: error))
        }

        host.start()
    }

    func sceneWillEnterForeground(_ scene: UIScene) {
        host?.applicationDidBecomeActive()
    }

    func sceneWillResignActive(_ scene: UIScene) {
        host?.applicationWillResignActive()
    }

    func sceneDidEnterBackground(_ scene: UIScene) {
        NSLog("[m7a-ios-host] WARNING: app entered background; iOS suspends the app and the cloud game will stall")
        host?.applicationDidEnterBackground()
    }
}