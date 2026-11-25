"""Open a saved IQ recording in GNU Radio time, spectrum, and waterfall displays."""

import argparse
import json
import sys
from pathlib import Path

from PyQt5 import Qt, sip
from gnuradio import blocks, gr, qtgui
from gnuradio.fft import window

from analyze_iq import load_capture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    try:
        _, sample_rate = load_capture(args.capture)
        metadata = json.loads(args.capture.with_suffix(".json").read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    app = Qt.QApplication.instance() or Qt.QApplication(sys.argv)
    widget = Qt.QWidget()
    widget.setWindowTitle(f"R1 IQ replay · {args.capture.name}")
    layout = Qt.QVBoxLayout(widget)
    flowgraph = gr.top_block("R1 file replay")
    source = blocks.file_source(gr.sizeof_gr_complex, str(args.capture), True)
    throttle = blocks.throttle(gr.sizeof_gr_complex, sample_rate, True)
    center = metadata.get("center_frequency_hz", 0)
    time_display = qtgui.time_sink_c(1024, sample_rate, "IQ samples", 1)
    spectrum = qtgui.freq_sink_c(
        2048, window.WIN_BLACKMAN_hARRIS, center, sample_rate, "Spectrum", 1
    )
    waterfall = qtgui.waterfall_sink_c(
        2048, window.WIN_BLACKMAN_hARRIS, center, sample_rate, "Waterfall", 1
    )
    flowgraph.connect(source, throttle)
    for display in (time_display, spectrum, waterfall):
        flowgraph.connect(throttle, display)
        layout.addWidget(sip.wrapinstance(display.qwidget(), Qt.QWidget))
    widget.resize(1100, 850)
    widget.show()
    flowgraph.start()
    try:
        app.exec_()
    finally:
        flowgraph.stop()
        flowgraph.wait()


if __name__ == "__main__":
    main()
