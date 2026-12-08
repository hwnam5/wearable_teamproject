"""imu_label_gui_v3 (v2 대비: imu_logger_v2 에 맞춰 상태 표시 변경 - 녹화 처음 2초 STILL 표시, loop 시간 표시) : imu_logger_v2.ino 용 라벨링 UI.
  python imu_label_gui_v3.py                 (포트 자동 검색 후 연결, 못 찾으면 목록에서 선택)
  python imu_label_gui_v3.py --port COM3     (바로 연결)
필요: pip install pyserial   (tkinter 는 파이썬에 기본 포함)

역할: 버튼으로 '지금 저장 중인 데이터의 라벨'을 아두이노에 알려준다. 데이터 자체는 아두이노가 SD 카드에 저장한다(라벨 열 포함).
  라벨 버튼 / 키 0~5 : 0 IDLE, 1 CW turn walk, 2 CCW turn walk, 3 Stairs up, 4 Stairs down, 5 Sit-to-stand
  START / STOP (키 Space) : 스위치를 내리고 올리는 것과 같음 (USB 연결된 상태에서 PC 로 시작/종료)
  주의: 포트를 열면 MEGA 가 재시작되어 센서 준비에 몇 초 걸린다. 상태창이 READY 가 될 때까지 기다릴 것.
"""
import sys, time, queue, threading
import tkinter as tk
from tkinter import ttk

BAUD = 115200
ACTIONS = [(0, "IDLE"), (1, "CW turn walk"), (2, "CCW turn walk"), (3, "Stairs up"), (4, "Stairs down"), (5, "Sit-to-stand")]
NAMES = dict(ACTIONS)
MODES = {0: ("INIT (sensors starting)", "#f0c040"), 1: ("READY", "#dddddd"), 2: ("RECORDING - STILL 2 s (가만히)", "#5cb85c"), 3: ("RECORDING", "#e05050")}
COLORS = {0: "#dddddd", 1: "#cfe3ff", 2: "#d9f0d0", 3: "#ffe3b8", 4: "#ffd0e0", 5: "#e6d6ff"}


class App:
    def __init__(self, root, port):
        self.root = root; self.ser = None; self.q = queue.Queue(); self.label = 0
        self.stat = dict(mode=None, dev_label=None, sw=0, hz=(0, 0, 0), sd=1, rows=0, file="-", err=0, loop=0, last=0.0)
        root.title("IMU label logger"); root.geometry("760x560")
        top = ttk.Frame(root); top.pack(fill="x", padx=8, pady=6)
        self.port_var = tk.StringVar(value=port or "")
        self.cb = ttk.Combobox(top, textvariable=self.port_var, width=28, values=self.ports()); self.cb.pack(side="left")
        ttk.Button(top, text="Refresh", command=lambda: self.cb.config(values=self.ports())).pack(side="left", padx=4)
        self.btn_conn = ttk.Button(top, text="Connect", command=self.toggle_conn); self.btn_conn.pack(side="left")
        self.lbl_conn = tk.Label(top, text="not connected", fg="#a00"); self.lbl_conn.pack(side="left", padx=10)

        self.lbl_mode = tk.Label(root, text="-", font=("Arial", 22, "bold"), bg="#dddddd", height=2); self.lbl_mode.pack(fill="x", padx=8)
        self.lbl_info = tk.Label(root, text="", font=("Consolas", 11), justify="left", anchor="w"); self.lbl_info.pack(fill="x", padx=10, pady=4)

        self.lbl_label = tk.Label(root, text="LABEL: 0 = IDLE", font=("Arial", 20, "bold"), bg=COLORS[0], height=2); self.lbl_label.pack(fill="x", padx=8, pady=4)
        grid = ttk.Frame(root); grid.pack(fill="x", padx=8)
        self.btns = {}
        for i, (k, n) in enumerate(ACTIONS):
            b = tk.Button(grid, takefocus=0, text=f"{n}  ({k})", font=("Arial", 12), height=2, bg=COLORS[k], command=lambda k=k: self.set_label(k))
            b.grid(row=i // 3, column=i % 3, sticky="nsew", padx=3, pady=3); self.btns[k] = b
        for c in range(3): grid.columnconfigure(c, weight=1)

        ctl = ttk.Frame(root); ctl.pack(fill="x", padx=8, pady=6)
        tk.Button(ctl, takefocus=0, text="START  (Space)", font=("Arial", 13, "bold"), bg="#bfe8bf", height=2, command=lambda: self.send(b"r")).pack(side="left", expand=True, fill="x", padx=3)
        tk.Button(ctl, takefocus=0, text="STOP  (Space)", font=("Arial", 13, "bold"), bg="#f5b5b5", height=2, command=lambda: self.send(b"x")).pack(side="left", expand=True, fill="x", padx=3)

        self.log = tk.Text(root, height=8, font=("Consolas", 9)); self.log.pack(fill="both", expand=True, padx=8, pady=4)
        for k in range(6): root.bind(str(k), lambda e, k=k: self.set_label(k))
        root.bind("<space>", lambda e: self.send(b"x" if self.stat["mode"] in (2, 3) else b"r"))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.set_label(0, send=False)
        self.root.after(100, self.tick)
        if not port:
            port = self.find_port()
            if port: self.port_var.set(port); self.say("자동으로 찾은 포트: " + port)
            else: self.say("포트를 자동으로 못 찾음 - 목록에서 고르고 Connect")
        if port: self.toggle_conn()

    @staticmethod
    def find_port():
        try:
            from serial.tools import list_ports
            ports = list(list_ports.comports())
        except Exception:
            return None
        for p in ports:                                   # 1) Arduino / Mega 이름 또는 vendor id
            info = f"{p.description} {p.manufacturer}".lower()
            if p.vid == 0x2341 or "arduino" in info or "mega" in info:
                return p.device
        for p in ports:                                   # 2) 호환 보드의 USB-시리얼 칩
            if p.vid in (0x1A86, 0x0403, 0x10C4):
                return p.device
        if len(ports) == 1:                               # 3) 포트가 하나뿐이면 그것
            return ports[0].device
        return None

    def ports(self):
        try:
            from serial.tools import list_ports
            return [p.device + "  " + (p.description or "") for p in list_ports.comports()]
        except Exception:
            return []

    def toggle_conn(self):
        if self.ser:
            self.disconnect(); return
        dev = self.port_var.get().split("  ")[0].strip()
        if not dev:
            self.say("포트를 고르세요"); return
        try:
            import serial
            self.ser = serial.Serial(dev, BAUD, timeout=0.3)
        except Exception as e:
            self.say(f"연결 실패: {e}"); self.ser = None; return
        self.btn_conn.config(text="Disconnect"); self.lbl_conn.config(text="connected " + dev, fg="#070")
        self.stat.update(mode=None, dev_label=None, last=0.0)
        threading.Thread(target=self.reader, args=(self.ser,), daemon=True).start()

    def disconnect(self):
        s, self.ser = self.ser, None
        try:
            if s: s.close()
        except Exception: pass
        self.btn_conn.config(text="Connect"); self.lbl_conn.config(text="not connected", fg="#a00")

    def close(self):
        self.disconnect(); self.root.destroy()

    def reader(self, ser):
        while self.ser is ser:
            try:
                line = ser.readline().decode("utf-8", "ignore").strip()
            except Exception:
                self.q.put(("!", "serial read error - 연결이 끊김")); break
            if line: self.q.put(("L", line))
        if self.ser is ser: self.q.put(("DISC", ""))

    def send(self, b):
        try:
            if self.ser: self.ser.write(b)
            else: self.say("연결되지 않음")
        except Exception as e:
            self.say(f"전송 실패: {e}")

    def set_label(self, k, send=True):
        self.label = k
        self.lbl_label.config(text=f"LABEL: {k} = {NAMES[k]}", bg=COLORS[k])
        for kk, b in self.btns.items(): b.config(relief="sunken" if kk == k else "raised")
        if send: self.send(str(k).encode())

    def say(self, t):
        self.log.insert("end", t + "\n"); self.log.see("end")

    def tick(self):
        try:
            while True:
                kind, line = self.q.get_nowait()
                if kind == "DISC": self.disconnect(); self.say("연결이 끊김"); continue
                if kind == "!": self.say(line); continue
                if line.startswith("S,"):
                    p = line.split(",")
                    try:
                        self.stat.update(mode=int(p[1]), dev_label=int(p[2]), sw=int(p[3]), hz=(int(p[4]), int(p[5]), int(p[6])), sd=int(p[7]),
                                         rows=int(p[8]), file=p[9], err=int(p[10]), loop=int(p[11]) if len(p) > 11 else 0, last=time.time())
                    except (ValueError, IndexError): pass
                    if self.stat["dev_label"] != self.label: self.send(str(self.label).encode())   # 아두이노 라벨이 UI 와 다르면 다시 보냄
                else:
                    self.say(line)
        except queue.Empty:
            pass
        s = self.stat
        if self.ser and s["mode"] is not None and time.time() - s["last"] < 3:
            txt, col = MODES.get(s["mode"], ("?", "#dddddd"))
            if s["err"]: txt, col = f"ERROR (red LED blinking) code {s['err']} - 스위치를 올리면 재시작", "#e08080"
            elif not s["sd"]: txt, col = "SD CARD FAULT (blue LED)", "#8ab4f8"
            self.lbl_mode.config(text=txt, bg=col)
            self.lbl_info.config(text=f"device label {s['dev_label']}   file {s['file']}   rows {s['rows']}   switch {'DOWN' if s['sw'] else 'UP'}\n"
                                      f"sensor rate (Hz)  BNO {s['hz'][0]}   ISM1 {s['hz'][1]}   ISM2 {s['hz'][2]}   loop max {s['loop']} ms")
        else:
            self.lbl_mode.config(text="no status from Arduino" if self.ser else "-", bg="#dddddd")
        self.root.after(100, self.tick)


if __name__ == "__main__":
    port = sys.argv[sys.argv.index("--port") + 1] if "--port" in sys.argv else None
    root = tk.Tk(); App(root, port); root.mainloop()
