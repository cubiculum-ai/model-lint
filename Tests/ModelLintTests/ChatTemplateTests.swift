import Testing
import Foundation
@testable import ModelLint

/// What counts as a bundle's chat template, read off real files in a temporary bundle.
@Suite("chat templates")
struct ChatTemplateTests {

    /// Write `files` (relative path to contents) as a bundle `org/model` in a fresh temporary root.
    /// `read` needs at least one `.safetensors` file; an empty one has no tensors, which is all
    /// these checks need.
    private func makeBundle(_ files: [String: String]) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("chat-template-\(UUID().uuidString)/org/model")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for (path, text) in files.merging(["model.safetensors": ""], uniquingKeysWith: { a, _ in a }) {
            try Data(text.utf8).write(to: dir.appendingPathComponent(path))
        }
        return dir
    }

    private func cleanUp(_ dir: URL) {
        try? FileManager.default.removeItem(at: dir.deletingLastPathComponent().deletingLastPathComponent())
    }

    /// mlx-community/Qwen3-ASR-0.6B-8bit and Qwen3-ForcedAligner-0.6B-8bit carry their template only
    /// in `chat_template.json`, the file Hugging Face processors read, and vmlx loads it from there
    /// (`JangLoader.resolveChatTemplateSidecarSubstitution`). Both were reported as shipping none.
    @Test("a template in chat_template.json counts as a chat template")
    func processorTemplateCounts() throws {
        let dir = try makeBundle([
            "config.json": #"{"model_type": "qwen3_asr"}"#,
            "tokenizer_config.json": #"{"eos_token": "<|im_end|>"}"#,
            "chat_template.json": #"{"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}"#,
        ])
        defer { cleanUp(dir) }
        let r = try #require(BundleReader.read(dir))
        #expect(r.kind == .chatLLM)
        #expect(r.hasChatTemplate)
        #expect(!BundleReader.findings(for: r).contains { $0.kind == .missingChatTemplate })
    }

    /// The check must still fire when there really is no template anywhere.
    @Test("a chat model with no template in any of the three places is still reported")
    func noTemplateIsStillReported() throws {
        let dir = try makeBundle([
            "config.json": #"{"model_type": "qwen3"}"#,
            "tokenizer_config.json": #"{"eos_token": "<|im_end|>"}"#,
        ])
        defer { cleanUp(dir) }
        let r = try #require(BundleReader.read(dir))
        #expect(!r.hasChatTemplate)
        #expect(BundleReader.findings(for: r).contains { $0.kind == .missingChatTemplate })
    }
}
