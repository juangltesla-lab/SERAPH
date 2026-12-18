"""Entrypoint de Manim. Solo recibe datos de trazados numéricos, nunca código remoto."""
import json
from pathlib import Path
import sys

from manim import Scene, VGroup, VMobject, Text, Dot, UpdateFromAlphaFunc, config, linear


class LessonFilm(Scene):
    def construct(self):
        data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        frames = data["frames"]
        self.camera.background_color = "#07131d"

        def text(label, y, size, color):
            obj = Text(label, font="Segoe UI", font_size=size, color=color)
            if obj.width > 12.7:
                obj.scale_to_fit_width(12.7)
            return obj.move_to([0, y, 0])

        self.add(text(data["title"], 3.47, 29, "#f7e3bf"),
                 text(data["legend"], 2.94, 17, "#b7d8eb"),
                 text(data["equation"], -3.47, 21, "#84e6d1"))
        layer = VGroup()
        idx = [-1]

        def draw(group, p):
            i = round(p * (len(frames)-1))
            if idx[0] == i:
                return
            idx[0] = i
            group.remove(*list(group.submobjects))
            for curve in frames[i]["paths"]:
                pts = [[x, y, 0] for x, y in curve["points"]]
                if curve["dots"]:
                    group.add(*(Dot(point, radius=.11, color=curve["color"]) for point in pts))
                elif len(pts) > 1:
                    line = VMobject(color=curve["color"], stroke_width=3)
                    line.set_points_as_corners(pts)
                    if curve["fill"]:
                        line.set_fill(curve["color"], opacity=.42)
                    group.add(line)

        draw(layer, 0)
        self.add(layer)
        self.wait(.5)
        self.play(UpdateFromAlphaFunc(layer, draw, rate_func=linear), run_time=data["duration"])
        self.wait(1.4)


if __name__ == "__main__":
    config.media_dir = str(Path.cwd() / "media")
    config.pixel_width, config.pixel_height, config.frame_rate = 1280, 720, 24
    config.disable_caching = True
    config.progress_bar = "none"
    config.output_file = "lesson"
    config.format = "mp4"
    film = LessonFilm()
    film.render()
    Path("output.txt").write_text(str(film.renderer.file_writer.movie_file_path), encoding="utf-8")
