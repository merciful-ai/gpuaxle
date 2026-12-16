import AppKit
import WebKit
import UniformTypeIdentifiers

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate, WKUIDelegate {
    private var window: NSWindow!
    private var webView: WKWebView!
    private var backend: Process?
    private var startupTimer: Timer?
    private var origin: URL?
    private var readyFile: URL!
    private var dataDirectory: URL!
    private var resources: URL!
    private var quitting = false
    private var pageReady = false
    private var pendingPath: String?
    private var smokeDirectory: URL?
    private var smokeStarted = false
    private var terminationPending = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.appearance = NSAppearance(named: .aqua)
        if let index = CommandLine.arguments.firstIndex(of: "--smoke-test"), index + 1 < CommandLine.arguments.count {
            smokeDirectory = URL(fileURLWithPath: CommandLine.arguments[index + 1], isDirectory: true)
        }
        if let index = CommandLine.arguments.firstIndex(of: "--model"), index + 1 < CommandLine.arguments.count {
            pendingPath = CommandLine.arguments[index + 1]
        }
        installMenus()
        makeWindow()
        do { try startBackend() } catch { fail("Could not start the local model engine.", detail: error.localizedDescription) }
        NSApp.activate(ignoringOtherApps: true)
    }

    private func makeWindow() {
        let controller = WKUserContentController()
        controller.add(self, name: "gpuaxle")
        let config = WKWebViewConfiguration()
        config.userContentController = controller
        if smokeDirectory != nil { config.websiteDataStore = .nonPersistent() }
        webView = WKWebView(frame: NSRect(x: 0, y: 0, width: 1280, height: 850), configuration: config)
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.allowsBackForwardNavigationGestures = false
        webView.allowsMagnification = false
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 850), styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "gpuaxle — Model Workbook"
        window.minSize = NSSize(width: 880, height: 620)
        window.contentView = webView
        window.setFrameAutosaveName("GpuaxleWorkbookWindow")
        window.center()
        window.makeKeyAndOrderFront(nil)
        webView.loadHTMLString("<html><body style='font:13px -apple-system;background:#eef2f5;color:#718896;display:grid;place-items:center;height:95vh'><div>Starting gpuaxle…</div></body></html>", baseURL: nil)
    }

    private func startBackend() throws {
        resources = Bundle.main.resourceURL!
        let manager = FileManager.default
        if let smoke = smokeDirectory {
            dataDirectory = smoke.appendingPathComponent("support", isDirectory: true)
        } else {
            dataDirectory = try manager.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true).appendingPathComponent("gpuaxle", isDirectory: true)
            if !manager.fileExists(atPath: dataDirectory.path) {
                let previous = dataDirectory.deletingLastPathComponent().appendingPathComponent("gpucel", isDirectory: true)
                try manager.createDirectory(at: dataDirectory, withIntermediateDirectories: true)
                for name in ["settings.json", "workbook.json"] {
                    let source = previous.appendingPathComponent(name)
                    if manager.fileExists(atPath: source.path) { try? manager.copyItem(at: source, to: dataDirectory.appendingPathComponent(name)) }
                }
            }
        }
        try manager.createDirectory(at: dataDirectory, withIntermediateDirectories: true)
        readyFile = dataDirectory.appendingPathComponent("ready-\(UUID().uuidString).json")
        let logURL = dataDirectory.appendingPathComponent("engine.log")
        manager.createFile(atPath: logURL.path, contents: nil)
        let log = try FileHandle(forWritingTo: logURL)
        let process = Process()
        process.executableURL = resources.appendingPathComponent("backend/gpuaxle-backend")
        process.currentDirectoryURL = resources
        process.arguments = ["--port", "0", "--web-root", resources.appendingPathComponent("web").path, "--data-dir", dataDirectory.path, "--ready-file", readyFile.path, "--parent-pid", String(ProcessInfo.processInfo.processIdentifier)]
        let demo = resources.appendingPathComponent("models/SmolLM2-135M-Instruct-Q4_K_M.gguf")
        if manager.fileExists(atPath: demo.path) { process.arguments! += ["--demo", demo.path] }
        // The model choice is delivered after startup so the app can display errors.
        var environment = ProcessInfo.processInfo.environment
        environment.removeValue(forKey: "PYTHONHOME")
        environment.removeValue(forKey: "PYTHONPATH")
        process.environment = environment
        process.standardOutput = log
        process.standardError = log
        process.terminationHandler = { [weak self] child in
            DispatchQueue.main.async {
                guard let self, !self.quitting else { return }
                self.fail("The local model engine stopped.", detail: "Exit status \(child.terminationStatus). See \(logURL.path).")
            }
        }
        try process.run()
        backend = process
        let deadline = Date().addingTimeInterval(40)
        startupTimer = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] timer in
            MainActor.assumeIsolated {
                guard let self else { timer.invalidate(); return }
                if let bytes = try? Data(contentsOf: self.readyFile),
                   let value = try? JSONSerialization.jsonObject(with: bytes) as? [String: Any],
                   let address = value["url"] as? String, let url = URL(string: address), url.host == "127.0.0.1" {
                    timer.invalidate()
                    self.origin = url
                    self.webView.load(URLRequest(url: url))
                } else if Date() > deadline {
                    timer.invalidate()
                    self.fail("The model engine did not become ready.", detail: "See \(logURL.path).")
                }
            }
        }
    }

    private func installMenus() {
        let menu = NSMenu()
        func section(_ title: String) -> NSMenu {
            let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            let submenu = NSMenu(title: title)
            item.submenu = submenu
            menu.addItem(item)
            return submenu
        }
        func add(_ menu: NSMenu, _ title: String, _ action: Selector, _ key: String = "", shift: Bool = false) {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.target = self
            if shift { item.keyEquivalentModifierMask = [.command, .shift] }
            menu.addItem(item)
        }
        let app = section("gpuaxle")
        add(app, "About gpuaxle", #selector(about))
        app.addItem(.separator())
        app.addItem(withTitle: "Hide gpuaxle", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "Hide Others", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h").keyEquivalentModifierMask = [.command, .option]
        app.addItem(withTitle: "Show All", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Quit gpuaxle", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let file = section("File")
        add(file, "Open Model…", #selector(openModel), "o")
        file.addItem(.separator())
        add(file, "Import CSV…", #selector(importCSV), "i", shift: true)
        add(file, "Export Worksheet as CSV…", #selector(exportCSV), "e", shift: true)
        file.addItem(.separator())
        file.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        let edit = section("Edit")
        add(edit, "Undo", #selector(undo), "z")
        add(edit, "Redo", #selector(redo), "z", shift: true)
        edit.addItem(.separator())
        for (name, action, key) in [("Cut", "cut:", "x"), ("Copy", "copy:", "c"), ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")] {
            edit.addItem(withTitle: name, action: NSSelectorFromString(action), keyEquivalent: key)
        }
        let sheet = section("Sheet")
        add(sheet, "Worksheet", #selector(worksheet), "1")
        add(sheet, "Prompt", #selector(prompt), "2")
        add(sheet, "Weights", #selector(weights), "3")
        add(sheet, "Compute", #selector(compute), "4")
        add(sheet, "Trace", #selector(trace), "5")
        sheet.addItem(.separator())
        add(sheet, "Calculate Next Token", #selector(calculate), "\r")
        let windowMenu = section("Window")
        windowMenu.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windowMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        NSApp.windowsMenu = windowMenu
        let help = section("Help")
        add(help, "How the Workbook Works", #selector(about))
        NSApp.mainMenu = menu
    }

    private func send(_ action: String, _ value: String? = nil) {
        guard pageReady else { return }
        let args = try! JSONSerialization.data(withJSONObject: [action, value ?? ""])
        let json = String(data: args, encoding: .utf8)!
        webView.evaluateJavaScript("window.gpuaxle.command(...\(json))", completionHandler: nil)
    }

    @objc private func openModel() {
        guard pageReady else { return }
        let panel = NSOpenPanel()
        panel.title = "Open Model"
        panel.message = "Choose a GGUF file or an Ollama model blob. The file is opened read-only."
        panel.prompt = "Open Model"
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.showsHiddenFiles = true
        if let path = UserDefaults.standard.string(forKey: "LastModelDirectory") { panel.directoryURL = URL(fileURLWithPath: path) }
        panel.beginSheetModal(for: window) { [weak self] response in
            guard response == .OK, let url = panel.url else { return }
            UserDefaults.standard.set(url.deletingLastPathComponent().path, forKey: "LastModelDirectory")
            self?.send("openPath", url.path)
        }
    }
    @objc private func importCSV() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.commaSeparatedText, .plainText]
        panel.canChooseDirectories = false
        panel.beginSheetModal(for: window) { [weak self] response in
            guard response == .OK, let url = panel.url else { return }
            do {
                let data = try Data(contentsOf: url)
                guard data.count <= 5_000_000, let text = String(data: data, encoding: .utf8) else { throw CocoaError(.fileReadCorruptFile) }
                self?.send("importText", text)
            } catch { self?.showError("Could not import CSV.", error.localizedDescription) }
        }
    }
    private func saveCSV(_ text: String) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "gpuaxle-worksheet.csv"
        panel.allowedContentTypes = [.commaSeparatedText]
        panel.beginSheetModal(for: window) { [weak self] response in
            guard response == .OK, let url = panel.url else { return }
            do { try text.write(to: url, atomically: true, encoding: .utf8) }
            catch { self?.showError("Could not export CSV.", error.localizedDescription) }
        }
    }
    @objc private func exportCSV() { send("export") }
    @objc private func calculate() { send("calculate") }
    @objc private func worksheet() { send("worksheet") }
    @objc private func prompt() { send("prompt") }
    @objc private func weights() { send("weights") }
    @objc private func compute() { send("compute") }
    @objc private func trace() { send("trace") }
    @objc private func undo() { send("undo") }
    @objc private func redo() { send("redo") }
    @objc private func about() { send("about") }

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame,
              let page = message.frameInfo.request.url, page.host == origin?.host, page.port == origin?.port,
              let body = message.body as? [String: Any], let action = body["action"] as? String else { return }
        switch action {
        case "ready":
            pageReady = true
            if let path = pendingPath { send("openPath", path); pendingPath = nil }
            if smokeDirectory != nil && !smokeStarted { smokeStarted = true; startSmokeTest() }
        case "openModel": openModel()
        case "importCSV": importCSV()
        case "exportCSV": if let text = body["text"] as? String { saveCSV(text) }
        case "title": if let title = body["title"] as? String { window.title = "\(title) — gpuaxle" }
        default: break
        }
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url else { decisionHandler(.cancel); return }
        if url.absoluteString == "about:blank" || url.host == origin?.host && url.port == origin?.port {
            decisionHandler(.allow)
        } else {
            decisionHandler(.cancel)
        }
    }

    func application(_ sender: NSApplication, openFiles filenames: [String]) {
        if let path = filenames.first { if pageReady { send("openPath", path) } else { pendingPath = path } }
        sender.reply(toOpenOrPrint: .success)
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard pageReady, !quitting else { return .terminateNow }
        guard !terminationPending else { return .terminateLater }
        terminationPending = true
        self.webView.callAsyncJavaScript("if(window.gpuaxle?.flush) await window.gpuaxle.flush(); return true;", arguments: [:], in: nil, in: .page) { [weak self] _ in
            guard let self, self.terminationPending else { return }
            self.terminationPending = false
            sender.reply(toApplicationShouldTerminate: true)
        }
        DispatchQueue.main.asyncAfter(deadline: .now()+5) { [weak self] in
            guard let self, self.terminationPending else { return }
            self.terminationPending = false
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }
    func applicationWillTerminate(_ notification: Notification) {
        quitting = true
        startupTimer?.invalidate()
        if backend?.isRunning == true { backend?.terminate() }
        if let file = readyFile { try? FileManager.default.removeItem(at: file) }
        webView?.configuration.userContentController.removeScriptMessageHandler(forName: "gpuaxle")
    }
    private func showError(_ title: String, _ detail: String) {
        let alert = NSAlert(); alert.messageText = title; alert.informativeText = detail; alert.alertStyle = .warning
        alert.beginSheetModal(for: window)
    }
    private func fail(_ title: String, detail: String) {
        if let smoke = smokeDirectory {
            try? FileManager.default.createDirectory(at: smoke, withIntermediateDirectories: true)
            let data = try? JSONSerialization.data(withJSONObject: ["ok": false, "error": title+" "+detail], options: [.prettyPrinted])
            try? data?.write(to: smoke.appendingPathComponent("report.json"))
            NSApp.terminate(nil)
        } else { showError(title, detail) }
    }

    private func startSmokeTest() {
        let script = """
        const wait = async (test, label) => { for(let i=0;i<600;i++){if(test())return;await new Promise(r=>setTimeout(r,100));}throw Error('Timed out: '+label); };
        await wait(()=>document.querySelector('#token-count').textContent!=='','token preview');
        window.gpuaxle.command('prompt');
        const input=document.querySelector('#prompt');
        input.value='The capital of France is';input.dispatchEvent(new Event('input',{bubbles:true}));
        window.gpuaxle.command('calculate');
        await wait(()=>document.querySelector('#trace-count').textContent!=='','GPU calculation');
        await wait(()=>document.querySelector('#run').disabled===false,'calculation complete');
        const address=document.querySelector('#cell-address');address.value='B4';address.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
        const output=document.querySelector('canvas').getAttribute('aria-description');
        if(!output.includes('Paris'))throw Error('Unexpected next token: '+output);
        address.value='D9';address.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
        await wait(()=>!document.querySelector('canvas').getAttribute('aria-description').includes('#LOADING'),'embedding scalar');
        const embeddingFormula=document.querySelector('#formula').value;
        if(!embeddingFormula.startsWith('=WEIGHT('))throw Error('No embedding formula');
        document.querySelector('#reveal-token').click();
        await wait(()=>document.querySelector('#tile-status').textContent.includes('decoded'),'GGUF tile');
        const weightFormula=document.querySelector('#formula').value;
        const source=document.querySelector('#run-meta').textContent;
        if(!source.includes('Spreadsheet'))throw Error('Prediction did not use spreadsheet executor');
        window.gpuaxle.command('compute');
        const computeFormula=document.querySelector('#formula').value;
        if(!computeFormula.startsWith('=GATHER('))throw Error('Missing executable embedding cell');
        if(Number(document.querySelector('canvas').getAttribute('aria-rowcount'))<800)throw Error('Incomplete computation sheet');
        window.gpuaxle.command('worksheet');
        address.value='A25';address.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
        const formula=document.querySelector('#formula');formula.value='Native persistence check';formula.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',bubbles:true}));
        window.gpuaxle.command('prompt');
        return {ok:true, engine:'WKWebView', source,computeFormula,native:document.documentElement.classList.contains('native'), output, embeddingFormula, weightFormula, captures:Number(document.querySelector('#trace-count').textContent), model:document.querySelector('#document-title').textContent, origin:location.origin};
        """
        self.webView.callAsyncJavaScript(script, arguments: [:], in: nil, in: .page) { [weak self] result in
            guard let self, let directory = self.smokeDirectory else { return }
            switch result {
            case .failure(let error): self.fail("Native smoke test failed.", detail: error.localizedDescription)
            case .success(let value):
                do {
                    let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
                    try data.write(to: directory.appendingPathComponent("report.json"))
                    self.webView.takeSnapshot(with: nil) { image, _ in
                        if let image, let tiff = image.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff), let png = bitmap.representation(using: .png, properties: [:]) {
                            try? png.write(to: directory.appendingPathComponent("window.png"))
                        }
                        NSApp.terminate(nil)
                    }
                } catch { self.fail("Could not write smoke test report.", detail: error.localizedDescription) }
            }
        }
    }
}

MainActor.assumeIsolated {
    let app = NSApplication.shared
    let delegate = AppDelegate()
    app.delegate = delegate
    app.run()
}
