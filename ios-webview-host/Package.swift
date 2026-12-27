// swift-tools-version: 6.0
// 三月七小助手（iOS）— SwiftPM 工程（供 xtool 在 Linux 上交叉编译 iOS App）
// macOS 原生构建仍可用 XcodeGen + project.yml。
import PackageDescription

let packageDir = Context.packageDirectory

let package = Package(
    name: "M7AWebViewHost",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        // xtool 要求：恰好一个 library product 作为主 App。
        .library(
            name: "M7AWebViewHost",
            targets: ["M7AWebViewHost"]
        ),
    ],
    targets: [
        // 内嵌 CPython 的 C 桥接层（静态链接 Vendor/python/lib/libpython3.15.a）
        .target(
            name: "PyBridge",
            path: "Sources/PyBridge",
            publicHeadersPath: "include",
            cSettings: [
                .headerSearchPath("../../Vendor/python/include/python3.15"),
            ]
        ),
        .target(
            name: "M7AWebViewHost",
            dependencies: ["PyBridge"],
            path: "Sources/M7AWebViewHost",
            swiftSettings: [
                .swiftLanguageMode(.v5),
            ],
            linkerSettings: [
                .unsafeFlags(["-L\(packageDir)/Vendor/python/lib", "-lpython3.15"]),
                .linkedLibrary("z"),
                .linkedLibrary("expat"),
                .linkedLibrary("sqlite3"),
                .linkedLibrary("bz2"),
                .linkedLibrary("lzma"),
                .linkedLibrary("iconv"),
                .linkedLibrary("clang_rt.ios"),
            ]
        ),
    ]
)
