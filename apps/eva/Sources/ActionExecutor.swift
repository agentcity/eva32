import AVFoundation
import Darwin
import Foundation

/// Действие, которое сервер прислал в SSE вместо того, чтобы играть звук у
/// себя (ADR 0024): `{"type":"action","side":0,"kind":"music.play",…}`.
///
/// `id` уникален в пределах ответа: по нему `ActionExecutor` не даёт выполнить
/// одно действие дважды и возвращает факт на сервер.
struct ActionCommand: Sendable, Equatable {
    let id: String
    let kind: String
    /// Название для `music.play`, направление/число для `*.volume`.
    let value: String
    /// Абсолютный `http(s)://…` или путь от адреса сервера (`/media/…`).
    let url: String?
    /// Скорость записи: 1 — обычная, 0,9 — медленнее (сказка).
    let rate: Double
    let side: Int

    init(
        id: String,
        kind: String,
        value: String = "",
        url: String? = nil,
        rate: Double = 1.0,
        side: Int = 0
    ) {
        self.id = id
        self.kind = kind
        self.value = value
        self.url = url
        self.rate = rate
        self.side = side
    }

    /// Разобрать объект SSE. `nil` — событие нельзя исполнить и не с чем
    /// сопоставить отчёт: без `id` идемпотентность и `POST /api/action/result`
    /// невозможны, поэтому такое действие просто пропускается.
    nonisolated static func parse(_ object: [String: Any]) -> ActionCommand? {
        guard let rawID = object["id"],
              let id = stringValue(rawID)?.trimmingCharacters(in: .whitespacesAndNewlines),
              !id.isEmpty
        else {
            return nil
        }
        let kind = (object["kind"] as? String)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let value = stringValue(object["value"])?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        var url: String?
        if let raw = object["url"] as? String {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty { url = trimmed }
        }
        return ActionCommand(
            id: id,
            kind: kind,
            value: value,
            url: url,
            rate: doubleValue(object["rate"]) ?? 1.0,
            side: (object["side"] as? NSNumber)?.intValue ?? 0
        )
    }

    /// Строка или число в строку: `value` сервер может прислать и как `55`.
    private nonisolated static func stringValue(_ raw: Any?) -> String? {
        if let text = raw as? String { return text }
        if let number = raw as? NSNumber { return number.stringValue }
        return nil
    }

    private nonisolated static func doubleValue(_ raw: Any?) -> Double? {
        if let number = raw as? NSNumber { return number.doubleValue }
        if let text = raw as? String {
            return Double(text.replacingOccurrences(of: ",", with: "."))
        }
        return nil
    }
}

/// Итог одного действия: `ok` и человеческий `detail` уходят на сервер и в
/// журнал. «Не нашла трек», «нет TCC», «файл не открылся» — это `ok:false`,
/// а не исключение: чат и UI не должны падать.
struct ActionResult: Sendable, Equatable {
    let ok: Bool
    let detail: String

    static func success(_ detail: String) -> ActionResult {
        ActionResult(ok: true, detail: detail)
    }

    static func failure(_ detail: String) -> ActionResult {
        ActionResult(ok: false, detail: detail)
    }
}

/// Последние исполненные `id` (не больше 64). Повторная доставка того же
/// действия — не второй запуск afplay/Music, а тишина.
struct RecentActionIDs: Sendable, Equatable {
    static let defaultCapacity = 64

    let capacity: Int
    private(set) var ids: [String] = []

    init(capacity: Int = RecentActionIDs.defaultCapacity) {
        self.capacity = max(1, capacity)
    }

    /// `true` — действие новое и его надо исполнить; `false` — уже было.
    mutating func insert(_ id: String) -> Bool {
        guard !ids.contains(id) else { return false }
        ids.append(id)
        if ids.count > capacity {
            ids.removeFirst(ids.count - capacity)
        }
        return true
    }

    func contains(_ id: String) -> Bool {
        ids.contains(id)
    }
}

/// Тексты отказов: один источник для журнала, UI и `detail` на сервере.
/// Формулировка TCC взята из `plugins/music/plugin.py` — человек должен
/// видеть, где именно включать автоматизацию, а не «ошибка -1743».
enum ActionTexts {
    static let permission = """
    macOS не разрешила управлять Music.app. Откройте Системные настройки → \
    Конфиденциальность и безопасность → Автоматизация и включите Music для \
    Евы (EVA). Если пункта нет — выполните в Терминале \
    tccutil reset AppleEvents и повторите команду: macOS спросит разрешение.
    """
    static let timeout =
        "Music.app не отвечает: macOS, похоже, ждёт разрешения на автоматизацию."
    static let object =
        "Music.app не нашла нужный объект — возможно, он удалён из библиотеки."
    static let generic = "Не удалось управлять Music.app: приложение закрыто или вернуло ошибку."
    static let missingOsascript = "Не могу управлять музыкой: на этом Mac нет osascript."
    static let noServer = "нет адреса сервера — не могу отправить отчёт"
    /// Действие прервано «Стоп, Ева»: это не ошибка UI, но и не выполнено.
    static let cancelled = "остановлено"

    static func unknownKind(_ kind: String) -> String {
        let trimmed = kind.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "неизвестное действие (kind не указан)" }
        return "неизвестное действие «\(trimmed)»"
    }
}

// MARK: - AppleScript

/// Результат запуска `/usr/bin/osascript`. Вынесен в отдельный тип, чтобы
/// отказ TCC и таймаут проверялись самотестом без запуска Music.app.
struct OsascriptOutcome: Sendable, Equatable {
    var status: Int32 = 0
    var stdout = ""
    var stderr = ""
    var timedOut = false
    var launchFailed = false
}

enum OsascriptRunner {
    /// Запустить AppleScript без shell и с таймаутом: первый запрос к Music.app
    /// может ждать диалог TCC, а вешать чат на этом нельзя.
    nonisolated static func run(
        _ script: String,
        timeout: TimeInterval = 5
    ) async -> OsascriptOutcome {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                continuation.resume(returning: runBlocking(script, timeout: timeout))
            }
        }
    }

    /// Синхронная часть: живёт на фоновой очереди и только там блокируется.
    nonisolated static func runBlocking(
        _ script: String,
        timeout: TimeInterval
    ) -> OsascriptOutcome {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-e", script]
        let out = Pipe()
        let err = Pipe()
        process.standardOutput = out
        process.standardError = err
        do {
            try process.run()
        } catch {
            var outcome = OsascriptOutcome()
            outcome.launchFailed = true
            outcome.stderr = error.localizedDescription
            return outcome
        }
        let deadline = Date().addingTimeInterval(max(0.1, timeout))
        while process.isRunning, Date() < deadline {
            Thread.sleep(forTimeInterval: 0.02)
        }
        var timedOut = false
        if process.isRunning {
            timedOut = true
            process.terminate()
            let killDeadline = Date().addingTimeInterval(0.3)
            while process.isRunning, Date() < killDeadline {
                Thread.sleep(forTimeInterval: 0.02)
            }
            if process.isRunning {
                kill(process.processIdentifier, SIGKILL)
            }
        }
        process.waitUntilExit()
        var outcome = OsascriptOutcome()
        outcome.status = process.terminationStatus
        outcome.timedOut = timedOut
        outcome.stdout = String(
            decoding: out.fileHandleForReading.readDataToEndOfFile(),
            as: UTF8.self
        ).trimmingCharacters(in: .whitespacesAndNewlines)
        outcome.stderr = String(
            decoding: err.fileHandleForReading.readDataToEndOfFile(),
            as: UTF8.self
        ).trimmingCharacters(in: .whitespacesAndNewlines)
        return outcome
    }
}

// MARK: - Music.app

@MainActor
protocol ActionMusicControlling: AnyObject {
    func play(_ query: String) async -> ActionResult
    func pause() async -> ActionResult
    func next() async -> ActionResult
    func previous() async -> ActionResult
    func stop() async -> ActionResult
}

/// Music.app через AppleScript — тот же путь, что `plugins/music/plugin.py`
/// (плейлист по имени → трек по имени → исполнитель).
@MainActor
final class MusicAppController: ActionMusicControlling {
    private let timeout: TimeInterval

    init(timeout: TimeInterval = 5) {
        self.timeout = timeout
    }

    func play(_ query: String) async -> ActionResult {
        let search = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let script = search.isEmpty
            ? "tell application \"Music\" to play"
            : MusicAppController.searchScript(search)
        let outcome = await OsascriptRunner.run(script, timeout: timeout)
        if let error = MusicAppController.errorDetail(outcome) {
            return .failure(error)
        }
        guard !search.isEmpty else {
            return .success("включаю музыку")
        }
        let lines = outcome.stdout
            .split(whereSeparator: \.isNewline)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        let marker = lines.first?.lowercased() ?? ""
        let name = lines.count > 1 ? lines[1] : search
        switch marker {
        case "playlist":
            return .success("играет плейлист «\(name)»")
        case "track":
            return .success("играет «\(name)»")
        case "artist":
            return .success("играет исполнитель «\(name)»")
        case "not-found":
            return .failure("не нашла в библиотеке «\(search)»")
        default:
            return .success("играет «\(name)»")
        }
    }

    func pause() async -> ActionResult {
        await simple("tell application \"Music\" to pause", detail: "пауза")
    }

    func next() async -> ActionResult {
        await simple("tell application \"Music\" to next track", detail: "следующий трек")
    }

    func previous() async -> ActionResult {
        await simple(
            "tell application \"Music\" to previous track",
            detail: "предыдущий трек"
        )
    }

    func stop() async -> ActionResult {
        await simple(
            "tell application \"Music\" to stop",
            detail: "музыка остановлена"
        )
    }

    private func simple(_ script: String, detail: String) async -> ActionResult {
        let outcome = await OsascriptRunner.run(script, timeout: timeout)
        if let error = MusicAppController.errorDetail(outcome) {
            return .failure(error)
        }
        return .success(detail)
    }

    /// Ошибка AppleScript или `nil`, если команда прошла. Отдельно вынесено
    /// `nonisolated`, чтобы TCC-текст проверялся без Music.app.
    nonisolated static func errorDetail(_ outcome: OsascriptOutcome) -> String? {
        if outcome.launchFailed { return ActionTexts.missingOsascript }
        if outcome.timedOut { return ActionTexts.timeout }
        guard outcome.status != 0 else { return nil }
        return errorDetail(stderr: outcome.stderr, status: outcome.status)
    }

    nonisolated static func errorDetail(stderr: String, status: Int32) -> String {
        let low = stderr.lowercased()
        let permissionMarkers = [
            "-1743", "-10004", "not authorized", "not allowed", "not permitted",
            "нарушение прав", "doesn't have permission",
        ]
        if permissionMarkers.contains(where: { low.contains($0) }) {
            return ActionTexts.permission
        }
        let objectMarkers = ["-1728", "can’t get", "can't get", "object not found", "не удалось найти"]
        if objectMarkers.contains(where: { low.contains($0) }) {
            return ActionTexts.object
        }
        let trimmed = stderr.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return status == 0 ? ActionTexts.generic : "\(ActionTexts.generic) (код \(status))"
        }
        return "\(ActionTexts.generic) \(trimmed.prefix(200))"
    }

    /// Строковый литерал AppleScript: пользовательская строка не может
    /// закрыть кавычку и дописать команду.
    nonisolated static func applescriptLiteral(_ value: String) -> String {
        let cleaned = value.map { character -> Character in
            switch character {
            case "\r", "\n", "\t", "\0": return " "
            default: return character
            }
        }
        let escaped = String(cleaned)
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        return "\"\(escaped)\""
    }

    /// Плейлист по имени → трек по имени → исполнитель (как в плагине).
    nonisolated static func searchScript(_ query: String) -> String {
        let literal = applescriptLiteral(query)
        return """
        set queryText to \(literal)
        tell application "Music"
            set matchedPlaylists to (every playlist whose name contains queryText)
            if (count of matchedPlaylists) > 0 then
                set chosen to item 1 of matchedPlaylists
                play chosen
                return "playlist" & linefeed & (name of chosen)
            end if
            set matchedTracks to (every track whose name contains queryText)
            if (count of matchedTracks) > 0 then
                set chosen to item 1 of matchedTracks
                play chosen
                return "track" & linefeed & (name of chosen)
            end if
            set matchedArtists to (every track whose artist contains queryText)
            if (count of matchedArtists) > 0 then
                set chosen to item 1 of matchedArtists
                play chosen
                return "artist" & linefeed & (artist of chosen) & " — " & (name of chosen)
            end if
        end tell
        return "not-found"
        """
    }
}

// MARK: - Системная громкость

@MainActor
protocol ActionVolumeControlling: AnyObject {
    /// `up`/`down` (или «громче»/«тише») и число 0…100.
    func set(_ value: String) async -> ActionResult
}

/// Громкость Mac через `osascript set volume output volume N`: у записи и
/// музыки нет отдельной громкости, которой можно управлять из приложения.
@MainActor
final class SystemVolumeController: ActionVolumeControlling {
    private let timeout: TimeInterval

    init(timeout: TimeInterval = 5) {
        self.timeout = timeout
    }

    func set(_ raw: String) async -> ActionResult {
        let value = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
            .replacingOccurrences(of: "ё", with: "е")
        if ["up", "louder", "громче", "погромче", "+", "more"].contains(value) {
            return await adjust(by: 10)
        }
        if ["down", "quieter", "тише", "потише", "-", "less"].contains(value) {
            return await adjust(by: -10)
        }
        if let number = Double(value.replacingOccurrences(of: ",", with: ".")) {
            return await apply(number)
        }
        if value.isEmpty {
            return .failure("не указана громкость")
        }
        return .failure("непонятная громкость «\(raw)»")
    }

    private func adjust(by delta: Double) async -> ActionResult {
        let outcome = await OsascriptRunner.run(
            "output volume of (get volume settings)",
            timeout: timeout
        )
        if let error = MusicAppController.errorDetail(outcome) {
            return .failure(error)
        }
        guard let current = Double(outcome.stdout) else {
            return .failure("не удалось прочитать системную громкость")
        }
        return await apply(current + delta)
    }

    private func apply(_ raw: Double) async -> ActionResult {
        let level = Int(min(max(raw.rounded(), 0), 100))
        let outcome = await OsascriptRunner.run(
            "set volume output volume \(level)",
            timeout: timeout
        )
        if let error = MusicAppController.errorDetail(outcome) {
            return .failure(error)
        }
        return .success("громкость \(level)")
    }
}

// MARK: - Запись сказки

@MainActor
protocol ActionAudioPlaying: AnyObject {
    var onFinished: (() -> Void)? { get set }
    var isPlaying: Bool { get }
    func play(url: URL, rate: Double) async -> ActionResult
    func stop()
}

/// Воспроизведение записи по HTTP. `AVAudioPlayer` с `enableRate` умеет 0,9
/// без изменения тона (в отличие от простого `rate` у `AVPlayer`): сказка
/// звучит медленнее, но не «проваливается».
@MainActor
final class ActionAudioDevice: ActionAudioPlaying {
    private var player: AVAudioPlayer?
    private var generation = 0
    var onFinished: (() -> Void)?

    var isPlaying: Bool { player?.isPlaying ?? false }

    func play(url: URL, rate: Double) async -> ActionResult {
        stop()
        generation += 1
        let token = generation
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        request.timeoutInterval = 30
        request.cachePolicy = .reloadIgnoringLocalCacheData
        let data: Data
        do {
            let (loaded, response) = try await URLSession.shared.data(for: request)
            guard token == generation else { return .failure(ActionTexts.cancelled) }
            if let http = response as? HTTPURLResponse,
               !(200..<300).contains(http.statusCode)
            {
                return .failure("файл не открылся: HTTP \(http.statusCode)")
            }
            guard !loaded.isEmpty else {
                return .failure("файл не открылся: сервер вернул пустой ответ")
            }
            data = loaded
        } catch {
            guard token == generation else { return .failure(ActionTexts.cancelled) }
            return .failure("файл не открылся: \(error.localizedDescription)")
        }
        guard token == generation else { return .failure(ActionTexts.cancelled) }
        do {
            let audio = try AVAudioPlayer(data: data)
            let speed = ActionExecutor.playbackRate(rate)
            audio.enableRate = true
            audio.rate = Float(speed)
            audio.prepareToPlay()
            guard audio.play() else {
                return .failure("файл не открылся: плеер не начал воспроизведение")
            }
            player = audio
            watch(generation: token)
            log("действие: играю запись \(url.lastPathComponent), "
                + "скорость \(ActionExecutor.formattedRate(speed))")
            return .success(speed == 1
                ? "играет запись"
                : "играет запись (скорость \(ActionExecutor.formattedRate(speed)))")
        } catch {
            return .failure("файл не открылся: \(error.localizedDescription)")
        }
    }

    func stop() {
        generation += 1
        player?.stop()
        player = nil
    }

    /// `AVAudioPlayer` не пересекает границу акторов: конец записи замечаем
    /// опросом `isPlaying`, как это уже делает `VoicePlayer`.
    private func watch(generation token: Int) {
        Task { [weak self] in
            try? await Task.sleep(nanoseconds: 200_000_000)
            guard let self, self.generation == token else { return }
            if let audio = self.player, audio.isPlaying {
                self.watch(generation: token)
                return
            }
            if self.player != nil {
                self.player = nil
                self.onFinished?()
            }
        }
    }
}

// MARK: - Исполнитель

/// Исполняет действия сервера на этом Mac и отчитывается за них.
///
/// Один экземпляр живёт в `AnswerController`: SSE-события `action` попадают
/// сюда, а «Стоп, Ева» зовёт `stop()` — он гасит и запись, и Music.app.
@MainActor
final class ActionExecutor {
    typealias ReportSender = (URLRequest) async -> String?
    typealias StateSender = (URLRequest) async -> Void

    private let music: any ActionMusicControlling
    private let volume: any ActionVolumeControlling
    private let audio: any ActionAudioPlaying
    private let reportSender: ReportSender
    private let stateSender: StateSender
    private var base: URL?
    private var recent = RecentActionIDs()
    private var generation = 0
    private var musicPlaying = false
    private var audioPlaying = false
    private var lastState: [String]?
    /// Очередь действий: один AppleScript за раз и порядок как в SSE.
    private var pending: [PendingAction] = []
    private var isDraining = false

    private struct PendingAction {
        let command: ActionCommand
        let base: URL?
        /// Поколение на момент прихода: после «Стоп» старые действия не
        /// должны внезапно запустить музыку.
        let generation: Int
    }

    /// Короткий ответ для окна: «действие: играет «Кино»» или понятная
    /// ошибка. `isError` — чтобы круг/статус подсветились красным.
    var onStatus: ((String, Bool) -> Void)?

    convenience init() {
        self.init(
            music: MusicAppController(),
            volume: SystemVolumeController(),
            audio: ActionAudioDevice()
        )
    }

    init(
        music: any ActionMusicControlling,
        volume: any ActionVolumeControlling,
        audio: any ActionAudioPlaying,
        reportSender: @escaping ReportSender = ActionExecutor.sendReportOverHTTP,
        stateSender: @escaping StateSender = ActionExecutor.sendStateOverHTTP
    ) {
        self.music = music
        self.volume = volume
        self.audio = audio
        self.reportSender = reportSender
        self.stateSender = stateSender
        audio.onFinished = { [weak self] in
            guard let self else { return }
            self.audioPlaying = false
            Task { await self.postState() }
        }
    }

    /// Новый ответ: сервер нумерует действия заново (`a-1`, `a-2`…), поэтому
    /// окно «последних 64» относится к одному ответу (ADR 0024). Без сброса
    /// второе «a-1» в следующем ответе считалось бы повтором и не сыграло.
    /// Состояние воспроизведения при этом не трогаем: музыка может играть.
    func beginAnswer() {
        recent = RecentActionIDs()
    }

    /// Поставить действие в очередь. SSE приходит пачкой (`music.play`,
    /// затем `music.pause`), а AppleScript-вызовы асинхронные: без очереди
    /// стоп мог обогнать play и музыка зазвучала бы после остановки.
    func enqueue(_ command: ActionCommand, base: URL?) {
        pending.append(PendingAction(
            command: command,
            base: base,
            generation: generation
        ))
        pump()
    }

    private func pump() {
        guard !isDraining, !pending.isEmpty else { return }
        isDraining = true
        let item = pending.removeFirst()
        Task { [weak self] in
            guard let self else { return }
            if item.generation == self.generation {
                await self.handle(item.command, base: item.base)
            } else {
                log("действие \(item.command.id): пропущено — было до «Стоп»")
            }
            self.isDraining = false
            self.pump()
        }
    }

    /// Полный цикл: идемпотентность → исполнение → журнал/UI → отчёт.
    /// `base` — адрес сервера, который прислал действие (для относительных
    /// URL и для `POST /api/action/result`).
    func handle(_ command: ActionCommand, base: URL?) async {
        if let base { self.base = base }
        guard recent.insert(command.id) else {
            log("действие \(command.id): повтор — уже исполнено, пропускаю")
            return
        }
        let result = await perform(command)
        let cancelled = result.detail == ActionTexts.cancelled
        if cancelled {
            log("действие \(command.id): остановлено — прервано «Стоп»")
        } else {
            log("действие \(command.id): \(result.ok ? "ok" : "ошибка") — \(result.detail)")
            // Короткий ответ в UI: «играет «Кино»», «громкость 60», а при
            // отказе — понятный текст с путём в Системные настройки. Успех не
            // подсвечиваем красным, ошибка — да (это же состояние круга).
            onStatus?("действие: \(result.detail)", !result.ok)
        }
        await report(command.id, result: result)
    }

    /// Синхронный «стоп» для `AnswerController.stop()`: запись гасится сразу
    /// (без ожидания сети), Music.app — в фоне.
    func stop() {
        generation += 1
        pending.removeAll()
        audio.stop()
        audioPlaying = false
        let wasMusic = musicPlaying
        musicPlaying = false
        Task { [weak self] in
            guard let self else { return }
            if wasMusic {
                _ = await self.music.stop()
            }
            await self.postState()
        }
    }

    /// То же, но с ожиданием — для самотеста и завершения приложения.
    func stopAll() async {
        generation += 1
        pending.removeAll()
        audio.stop()
        audioPlaying = false
        let wasMusic = musicPlaying
        musicPlaying = false
        if wasMusic {
            _ = await music.stop()
        }
        await postState()
    }

    /// Играет ли сейчас что-то, запущенное действием сервера.
    var isPlaying: Bool { musicPlaying || audioPlaying }

    // MARK: Исполнение

    private func perform(_ command: ActionCommand) async -> ActionResult {
        let token = generation
        switch command.kind {
        case "music.play":
            let result = await music.play(command.value)
            guard result.ok else { return result }
            if token != generation {
                _ = await music.stop()
                await setMusicPlaying(false)
                return .failure(ActionTexts.cancelled)
            }
            await setMusicPlaying(true)
            return result
        case "music.pause":
            let result = await music.pause()
            guard result.ok else { return result }
            await setMusicPlaying(false)
            return result
        case "music.next":
            let result = await music.next()
            guard result.ok else { return result }
            await setMusicPlaying(true)
            return result
        case "music.prev":
            let result = await music.previous()
            guard result.ok else { return result }
            await setMusicPlaying(true)
            return result
        case "music.stop":
            let result = await music.stop()
            guard result.ok else { return result }
            await setMusicPlaying(false)
            return result
        case "music.volume":
            return await volume.set(command.value)
        case "audio.play":
            guard let url = ActionExecutor.audioURL(command.url, base: base) else {
                return .failure("битый URL записи: \(command.url ?? "нет адреса")")
            }
            let result = await audio.play(url: url, rate: command.rate)
            guard result.ok else {
                // `play` сначала останавливает прошлую запись: даже при
                // ошибке новой она уже не звучит, состояние не должно врать.
                await setAudioPlaying(false)
                return result
            }
            if token != generation {
                audio.stop()
                await setAudioPlaying(false)
                return .failure(ActionTexts.cancelled)
            }
            await setAudioPlaying(true)
            return result
        case "audio.stop":
            audio.stop()
            await setAudioPlaying(false)
            return .success("запись остановлена")
        case "audio.volume":
            return await volume.set(command.value)
        default:
            return .failure(ActionTexts.unknownKind(command.kind))
        }
    }

    private func setMusicPlaying(_ playing: Bool) async {
        guard musicPlaying != playing else { return }
        musicPlaying = playing
        await postState()
    }

    private func setAudioPlaying(_ playing: Bool) async {
        guard audioPlaying != playing else { return }
        audioPlaying = playing
        await postState()
    }

    // MARK: Состояние

    /// `POST /api/audio/state {"playing":[…],"by":"device"}` — источник правды
    /// для 0236: пока музыка/запись играет, приложение не слушает микрофон.
    /// Ошибка отправки не ломает действие: сервер просто не узнает состояние.
    private func postState() async {
        guard let base else { return }
        var playing: [String] = []
        if musicPlaying { playing.append("music") }
        if audioPlaying { playing.append("audio") }
        guard playing != lastState else { return }
        lastState = playing
        var request = URLRequest(url: base.appendingPathComponent("api/audio/state"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 2
        request.httpBody = try? JSONSerialization.data(
            withJSONObject: ["playing": playing, "by": "device"]
        )
        await stateSender(request)
    }

    // MARK: Отчёт

    /// `POST /api/action/result {id, ok, detail}`, 3 с. Ошибка отчёта только
    /// пишется в журнал: действие уже выполнено, UI из-за сети не страдает.
    private func report(_ id: String, result: ActionResult) async {
        guard let base else {
            log("действие \(id): отчёт не отправлен — \(ActionTexts.noServer)")
            return
        }
        var request = URLRequest(url: base.appendingPathComponent("api/action/result"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.timeoutInterval = 3
        let payload: [String: Any] = [
            "id": id,
            "ok": result.ok,
            "detail": result.detail,
        ]
        guard let body = try? JSONSerialization.data(withJSONObject: payload) else {
            log("действие \(id): отчёт не собран")
            return
        }
        request.httpBody = body
        if let error = await reportSender(request) {
            log("действие \(id): отчёт не ушёл — \(error)")
        } else {
            log("действие \(id): отчёт отправлен")
        }
    }

    nonisolated static func sendReportOverHTTP(_ request: URLRequest) async -> String? {
        do {
            let (_, response) = try await URLSession.shared.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                return "сервер вернул не HTTP-ответ"
            }
            guard (200..<300).contains(http.statusCode) else {
                return "HTTP \(http.statusCode)"
            }
            return nil
        } catch {
            return "сеть: \(error.localizedDescription)"
        }
    }

    nonisolated static func sendStateOverHTTP(_ request: URLRequest) async {
        do {
            let (_, response) = try await URLSession.shared.data(for: request)
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            if !(200..<300).contains(code) {
                log("аудио: состояние не принято — HTTP \(code)")
            }
        } catch {
            log("аудио: состояние не отправлено — \(error.localizedDescription)")
        }
    }

    // MARK: Правила (проверяются самотестом)

    /// URL записи: абсолютный `http(s)` или путь от адреса сервера. `file://`
    /// и прочие схемы отбрасываются — сервер не должен читать диск Mac.
    nonisolated static func audioURL(_ raw: String?, base: URL?) -> URL? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if let absolute = URL(string: trimmed), let scheme = absolute.scheme {
            let lower = scheme.lowercased()
            guard lower == "http" || lower == "https" else { return nil }
            guard absolute.host != nil else { return nil }
            return absolute
        }
        guard let base else { return nil }
        return URL(string: trimmed, relativeTo: base)?.absoluteURL
    }

    /// `AVAudioPlayer` держит скорость в 0,5…2,0; 0 или мусор — обычная.
    nonisolated static func playbackRate(_ raw: Double) -> Double {
        guard raw.isFinite, raw > 0 else { return 1.0 }
        return min(max(raw, 0.5), 2.0)
    }

    nonisolated static func formattedRate(_ rate: Double) -> String {
        String(format: "%g", rate).replacingOccurrences(of: ".", with: ",")
    }
}
