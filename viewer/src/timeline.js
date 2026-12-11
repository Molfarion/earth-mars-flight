// Simulation clock: time in days from epoch0, play/pause, speed, slider.

export class Timeline {
  constructor(tEnd, { play, speed, slider, marks, onChange }) {
    this.tStart = 0;
    this.tEnd = tEnd;
    this.time = 0;
    this.playing = false;
    this.enabled = true; // listens to the space bar
    this.play = play;
    this.speed = speed;
    this.slider = slider;
    this.marks = marks;
    this.onChange = onChange;

    slider.max = String(tEnd);
    slider.addEventListener("input", () => this.set(Number(slider.value)));
    play.addEventListener("click", () => this.toggle());
    window.addEventListener("keydown", (e) => {
      if (this.enabled && e.code === "Space" && e.target.tagName !== "SELECT") {
        e.preventDefault();
        this.toggle();
      }
    });
  }

  toggle() {
    if (!this.playing && this.time >= this.tEnd) this.set(this.tStart);
    this.playing = !this.playing;
    this.play.textContent = this.playing ? "❚❚" : "▶";
  }

  set(time) {
    this.time = Math.min(Math.max(time, this.tStart), this.tEnd);
    this.slider.value = String(this.time);
    this.onChange(this.time);
  }

  // Change the limits; a time out of them is replaced by the given one (no onChange).
  setRange(tStart, tEnd, fallback) {
    this.tStart = tStart;
    this.tEnd = tEnd;
    if (this.time < tStart || this.time > tEnd) this.time = fallback;
    this.slider.min = String(tStart);
    this.slider.max = String(tEnd);
    this.slider.value = String(this.time);
  }

  // Go to a moment and stop there.
  jump(time) {
    if (this.playing) this.toggle();
    this.set(time);
  }

  // Show the flight on the slider: launch and arrival ticks with dates, a band between.
  mark(launch, arrival, color, format, arrivalName = "прибуття") {
    const span = this.tEnd - this.tStart;
    const left = `${((launch - this.tStart) / span) * 100}%`;
    const width = `${((arrival - launch) / span) * 100}%`;
    const band = document.createElement("div");
    band.className = "band";
    Object.assign(band.style, { left, width, background: color });
    for (const [name, t, side] of [["старт", launch, "start"], [arrivalName, arrival, "end"]]) {
      const tick = document.createElement("span");
      tick.className = side;
      tick.textContent = `${name} ${format(t)}`;
      band.append(tick);
    }
    this.marks.replaceChildren(band);
  }

  // Advance by dt seconds of real time.
  tick(dt) {
    if (!this.playing) return;
    const next = this.time + dt * Number(this.speed.value);
    if (next >= this.tEnd) this.toggle();
    this.set(next);
  }
}
