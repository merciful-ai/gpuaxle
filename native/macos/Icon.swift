import AppKit

let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
for size in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let pixels = size * scale
        let image = NSImage(size: NSSize(width: pixels, height: pixels))
        image.lockFocus()
        let context = NSGraphicsContext.current!.cgContext
        context.scaleBy(x: CGFloat(pixels)/1024, y: CGFloat(pixels)/1024)
        let outer = NSBezierPath(roundedRect: NSRect(x: 60, y: 60, width: 904, height: 904), xRadius: 195, yRadius: 195)
        NSColor(calibratedRed: 0.02, green: 0.62, blue: 0.76, alpha: 1).setFill()
        outer.fill()
        NSColor.white.withAlphaComponent(0.94).setStroke()
        let frame = NSBezierPath(roundedRect: NSRect(x: 233, y: 248, width: 558, height: 528), xRadius: 30, yRadius: 30)
        frame.lineWidth = 22
        frame.stroke()
        let grid = NSBezierPath()
        for x in [419, 605] { grid.move(to: NSPoint(x: x, y: 248)); grid.line(to: NSPoint(x: x, y: 776)) }
        for y in [424, 600] { grid.move(to: NSPoint(x: 233, y: y)); grid.line(to: NSPoint(x: 791, y: y)) }
        grid.lineWidth = 18
        grid.stroke()
        NSColor.white.withAlphaComponent(0.3).setFill()
        NSBezierPath(rect: NSRect(x: 427, y: 432, width: 170, height: 160)).fill()
        image.unlockFocus()
        let bitmap = NSBitmapImageRep(data: image.tiffRepresentation!)!
        let data = bitmap.representation(using: .png, properties: [:])!
        let suffix = scale == 2 ? "@2x" : ""
        try data.write(to: directory.appendingPathComponent("icon_\(size)x\(size)\(suffix).png"))
    }
}
