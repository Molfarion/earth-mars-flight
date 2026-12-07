// Simulation clock: time in days from epoch0, play/pause, speed, slider.

export class Timeline {
  constructor(tEnd, { play, speed, slider, onChange }) {
    this.tEnd = tEnd;
    this.time = 0;
    this.playing = false;
    this.play = play;
    this.speed = speed;
    this.slider = slider;
    this.onChange = onChange;

    slider.max = String(tEnd);
    slider.addEventListener("input", () => this.set(Number(slider.value)));
    play.addEventListener("click", () => this.toggle());
    window.addEventListener("keydown", (e) => {
      if (e.code === "Space" && e.target.tagName !== "SELECT") {
        e.preventDefault();
        this.toggle();
      }
    });
  }

  toggle() {
    if (!this.playing && this.time >= this.tEnd) this.set(0);
    this.playing = !this.playing;
    this.play.textContent = this.playing ? "❚❚" : "▶";
  }

  set(time) {
    this.time = Math.min(Math.max(time, 0), this.tEnd);
    this.slider.value = String(this.time);
    this.onChange(this.time);
  }

  // Advance by dt seconds of real time.
  tick(dt) {
    if (!this.playing) return;
    const next = this.time + dt * Number(this.speed.value);
    if (next >= this.tEnd) this.toggle();
    this.set(next);
  }
}
