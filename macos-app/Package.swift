// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "BookPDFStudio",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "BookPDFStudio", targets: ["BookPDFStudio"])
    ],
    targets: [
        .executableTarget(
            name: "BookPDFStudio",
            path: "Sources",
            swiftSettings: [
                .swiftLanguageMode(.v5)
            ]
        )
    ]
)
