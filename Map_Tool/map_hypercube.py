"""Desktop map for the three-state model with synthetic operating inputs."""

import json
import sys
from pathlib import Path

import numpy as np
import pygame
from pygame.locals import K_BACKSPACE, K_DELETE, K_ESCAPE, KEYDOWN, MOUSEBUTTONDOWN, MOUSEBUTTONUP, MOUSEMOTION, QUIT

MAP_DIR = Path(__file__).resolve().parent
ROOT = MAP_DIR.parent
sys.path.insert(0, str(ROOT / "src"))

from Three_States import Three_State_Hypercube
from geography import get_distance


CONFIG_PATH = ROOT / "data" / "synthetic_map.json"
ASSETS_DIR = ROOT / "assets"
FIGURES_DIR = MAP_DIR / "figures"
TRACTS_DIR = MAP_DIR / "tracts"

ICONSIZE = 30
FPS = 20
WINDOWWIDTH = int(1.4 * 917)
WINDOWHEIGHT = int(1.4 * 582)

BRIGHTBLUE = (0, 50, 255)
RED = (255, 64, 64)
BLACK = (0, 0, 0)

LEFT = 1
RIGHT = 3

MED = "ems"
FIRE = "fire"
JOINT = "joint"

# Reference points for converting between the original map image and latitude/longitude.
UPLEFT = (44.988032, -93.207538)
UPLEFT_PIX = (75, 43)
DOWNRIGHT = (44.890738, -93.004278)
DOWNRIGHT_PIX = (1140, 768)


def build_color_gradient(start_color, end_color, steps):
    start = np.array(start_color, dtype=float)
    end = np.array(end_color, dtype=float)
    return [
        tuple(int(round(value)) for value in color)
        for color in np.linspace(start, end, steps)
    ]


COLORS = build_color_gradient((244, 32, 8), (156, 245, 66), 20)


def fill_surface_rgb(surface, color):
    pixels = pygame.surfarray.pixels3d(surface)
    pixels[:, :] = color
    del pixels


def pixel_to_coordinates(pos):
    lat = UPLEFT[0] + (pos[1] - UPLEFT_PIX[1]) * (DOWNRIGHT[0] - UPLEFT[0]) / (DOWNRIGHT_PIX[1] - UPLEFT_PIX[1])
    lon = UPLEFT[1] + (pos[0] - UPLEFT_PIX[0]) * (DOWNRIGHT[1] - UPLEFT[1]) / (DOWNRIGHT_PIX[0] - UPLEFT_PIX[0])
    return (lat, lon)


def coordinates_to_pixel(latlong):
    pos_y = UPLEFT_PIX[1] + (latlong[0] - UPLEFT[0]) * (DOWNRIGHT_PIX[1] - UPLEFT_PIX[1]) / (DOWNRIGHT[0] - UPLEFT[0])
    pos_x = UPLEFT_PIX[0] + (latlong[1] - UPLEFT[1]) * (DOWNRIGHT_PIX[0] - UPLEFT_PIX[0]) / (DOWNRIGHT[1] - UPLEFT[1])
    return (int(round(pos_x)), int(round(pos_y)))


class UnitSprite(pygame.sprite.Sprite):
    def __init__(self, kind, image, pos):
        super().__init__()
        self.kind = kind
        self.image = image
        self.rect = self.image.get_rect(center=pos)
        self.pos = pos

    def update(self, pos):
        self.rect = self.image.get_rect(center=pos)
        self.pos = pos


class MapHypercubeGame:
    def __init__(self):
        self.running = True
        self.initialized = False

        self.clock = None
        self.display = None
        self.font = None
        self.font_medium = None
        self.font_large = None

        self.base_map = None
        self.bg_tract = None
        self.tract_images = []
        self.token_images = {}
        self.button_images = {}

        self.med_group = pygame.sprite.Group()
        self.fire_group = pygame.sprite.Group()
        self.joint_group = pygame.sprite.Group()

        with CONFIG_PATH.open(encoding="utf-8") as config_file:
            config = json.load(config_file)

        self.regions = config["regions"]
        self.census_latlong = [region["lat_lon"] for region in self.regions]
        self.tract_positions = [region["pixel_offset"] for region in self.regions]

        # Use synthetic call shares, fleet locations, and operating assumptions for data privacy.
        self.demand_shares = {
            service: np.array([region[f"synthetic_{service}_share"] for region in self.regions])
            for service in (MED, FIRE)
        }
        for service, shares in self.demand_shares.items():
            if not np.all(shares > 0) or not np.isclose(shares.sum(), 1.0):
                raise ValueError(f"{service.upper()} demand shares must be positive and sum to 1.")
        self.services = config["synthetic_services"]
        self.stations = config["synthetic_stations"]

        self.selected_token = None

        self.drag_kind = None
        self.drag_pos = None
        self.dragging_sprite = None
        self.drag_origin = None

        self.indicator = 0
        self.uti_indicator = 0

        self.time_e = np.array([])
        self.time_f = np.array([])
        self.mean_e = None
        self.mean_f = None
        self.rho_e = np.array([])
        self.rho_f = np.array([])
        self.color_map_e = np.array([], dtype=int)
        self.color_map_f = np.array([], dtype=int)

    def initialize(self):
        if self.initialized:
            return

        pygame.init()
        pygame.font.init()
        self.clock = pygame.time.Clock()
        self.display = pygame.display.set_mode((WINDOWWIDTH, WINDOWHEIGHT))
        pygame.display.set_caption("St. Paul, MN | Synthetic example")

        self.font = pygame.font.Font(None, 18)
        self.font_medium = pygame.font.Font(None, 28)
        self.font_large = pygame.font.Font(None, 42)

        self.cal_rect = pygame.Rect(WINDOWWIDTH - int(3 * ICONSIZE / 2), 0, ICONSIZE, ICONSIZE)
        self.med_pile_rect = pygame.Rect(WINDOWWIDTH - int(3 * ICONSIZE / 2), int(6 * ICONSIZE / 2), ICONSIZE, ICONSIZE)
        self.fire_pile_rect = pygame.Rect(WINDOWWIDTH - int(3 * ICONSIZE / 2), int(3 * ICONSIZE / 2), ICONSIZE, ICONSIZE)
        self.joint_pile_rect = pygame.Rect(WINDOWWIDTH - int(3 * ICONSIZE / 2), int(9 * ICONSIZE / 2), ICONSIZE, ICONSIZE)
        self.example_button_rect = pygame.Rect(WINDOWWIDTH - int(3 * ICONSIZE / 2), int(12 * ICONSIZE / 2), ICONSIZE, ICONSIZE)
        self.clear_button_rect = pygame.Rect(WINDOWWIDTH - int(3 * ICONSIZE / 2), int(15 * ICONSIZE / 2), ICONSIZE, ICONSIZE)
        self.indi_button_rect = pygame.Rect(WINDOWWIDTH - int(3 * ICONSIZE / 2), int(18 * ICONSIZE / 2), ICONSIZE, ICONSIZE)
        self.uti_button_rect = pygame.Rect(WINDOWWIDTH - int(3 * ICONSIZE / 2), int(21 * ICONSIZE / 2), ICONSIZE, ICONSIZE)

        self.load_assets()
        self.initialized = True

    def load_assets(self):
        self.base_map = self.load_image(FIGURES_DIR / "map.png", size=(WINDOWWIDTH, WINDOWHEIGHT))
        self.bg_tract = self.load_image(FIGURES_DIR / "tracts.png", size=(1073, 792))

        self.token_images = {
            MED: self.load_image(ASSETS_DIR / "med.png", size=(ICONSIZE, ICONSIZE)),
            FIRE: self.load_image(ASSETS_DIR / "fire.png", size=(ICONSIZE, ICONSIZE)),
            JOINT: self.load_image(ASSETS_DIR / "joint.png", size=(ICONSIZE, ICONSIZE)),
        }
        self.button_images = {
            "calculate": self.load_image(ASSETS_DIR / "start.png", size=(ICONSIZE, ICONSIZE)),
            "example": self.load_image(ASSETS_DIR / "stpaul.jpg", size=(ICONSIZE, ICONSIZE)),
            "clear": self.load_image(ASSETS_DIR / "clear-icon.png", size=(ICONSIZE, ICONSIZE)),
            "indicator": self.load_image(ASSETS_DIR / "switch.png", size=(ICONSIZE, ICONSIZE)),
            "utilization": self.load_image(ASSETS_DIR / "uti.png", size=(ICONSIZE, ICONSIZE)),
        }

        # Read masks in the same tract order as coordinates and call shares.
        self.tract_images = [
            self.load_image(TRACTS_DIR / f"{region['tract_id']}.png", scale=0.58)
            for region in self.regions
        ]

    def load_image(self, path, size=None, scale=None):
        image = pygame.image.load(str(path)).convert_alpha()
        if size is not None:
            return pygame.transform.smoothscale(image, size)
        if scale is not None:
            return pygame.transform.rotozoom(image, 0, scale)
        return image

    def clear_analysis(self):
        self.time_e = np.array([])
        self.time_f = np.array([])
        self.mean_e = None
        self.mean_f = None
        self.rho_e = np.array([])
        self.rho_f = np.array([])
        self.color_map_e = np.array([], dtype=int)
        self.color_map_f = np.array([], dtype=int)

    def group_for_kind(self, kind):
        if kind == MED:
            return self.med_group
        if kind == FIRE:
            return self.fire_group
        return self.joint_group

    def make_unit(self, kind, pos):
        return UnitSprite(kind, self.token_images[kind], pos)

    def sprites_for_hit_test(self):
        return list(self.joint_group) + list(self.fire_group) + list(self.med_group)

    def find_sprite(self, pos):
        for sprite in self.sprites_for_hit_test():
            if sprite.rect.collidepoint(pos):
                return sprite
        return None

    def delete_token_at(self, pos):
        sprite = self.find_sprite(pos)
        if sprite is None:
            return False

        if self.selected_token is sprite:
            self.selected_token = None
        sprite.kill()
        self.analyze()
        return True

    def clear_fleet(self):
        self.med_group.empty()
        self.fire_group.empty()
        self.joint_group.empty()
        self.selected_token = None
        self.clear_analysis()

    def load_example_fleet(self):
        self.clear_fleet()
        for station in self.stations:
            kind = station["kind"]
            pos = coordinates_to_pixel(station["lat_lon"])
            self.group_for_kind(kind).add(self.make_unit(kind, pos))
        self.analyze()

    def start_drag_from_pile(self, kind, pos):
        self.drag_kind = kind
        self.drag_pos = pos
        self.dragging_sprite = None

    def start_drag_existing(self, sprite, pos):
        self.selected_token = sprite
        self.drag_kind = sprite.kind
        self.drag_pos = pos
        self.dragging_sprite = sprite
        self.drag_origin = sprite.pos
        sprite.update(pos)

    def stop_drag(self, pos):
        if self.dragging_sprite is None:
            self.group_for_kind(self.drag_kind).add(self.make_unit(self.drag_kind, pos))
        else:
            self.dragging_sprite.update(pos)

        self.reset_drag()
        self.analyze()

    def cancel_drag(self):
        if self.dragging_sprite is not None:
            self.dragging_sprite.update(self.drag_origin)
        self.reset_drag()

    def reset_drag(self):
        self.drag_kind = None
        self.drag_pos = None
        self.dragging_sprite = None
        self.drag_origin = None

    def handle_keydown(self, event):
        if event.key in (K_DELETE, K_BACKSPACE) and self.selected_token is not None:
            self.cancel_drag()
            self.selected_token.kill()
            self.selected_token = None
            self.analyze()
        elif event.key == K_ESCAPE:
            self.cancel_drag()
            self.selected_token = None

    def handle_mouse_down(self, event):
        if event.button == RIGHT:
            if self.delete_token_at(event.pos):
                return
            if self.indi_button_rect.collidepoint(event.pos):
                self.indicator = 2
            return

        if event.button != LEFT or self.drag_kind is not None:
            return

        if self.cal_rect.collidepoint(event.pos):
            self.analyze()
            return

        if self.example_button_rect.collidepoint(event.pos):
            self.load_example_fleet()
            return

        if self.clear_button_rect.collidepoint(event.pos):
            self.clear_fleet()
            return

        if self.indi_button_rect.collidepoint(event.pos):
            self.indicator = (self.indicator + 1) % 2
            self.apply_indicator_colors()
            return

        if self.uti_button_rect.collidepoint(event.pos):
            self.uti_indicator = (self.uti_indicator + 1) % 2
            return

        sprite = self.find_sprite(event.pos)
        if sprite is not None:
            self.start_drag_existing(sprite, event.pos)
            return

        if self.med_pile_rect.collidepoint(event.pos):
            self.start_drag_from_pile(MED, event.pos)
            return

        if self.fire_pile_rect.collidepoint(event.pos):
            self.start_drag_from_pile(FIRE, event.pos)
            return

        if self.joint_pile_rect.collidepoint(event.pos):
            self.start_drag_from_pile(JOINT, event.pos)
            return

        self.selected_token = None

    def handle_mouse_motion(self, event):
        if self.drag_kind is None:
            return

        self.drag_pos = event.pos
        if self.dragging_sprite is not None:
            self.dragging_sprite.update(event.pos)

    def handle_mouse_up(self, event):
        if event.button != LEFT or self.drag_kind is None:
            return
        self.stop_drag(event.pos)

    def handle_events(self, events):
        for event in events:
            if event.type == QUIT:
                self.running = False
            elif event.type == KEYDOWN:
                self.handle_keydown(event)
            elif event.type == MOUSEBUTTONDOWN:
                self.handle_mouse_down(event)
            elif event.type == MOUSEMOTION:
                self.handle_mouse_motion(event)
            elif event.type == MOUSEBUTTONUP:
                self.handle_mouse_up(event)

    def apply_indicator_colors(self):
        if self.time_e.size == 0 or self.indicator not in (0, 1):
            return

        color_map = self.color_map_e if self.indicator == 0 else self.color_map_f
        for index, tract_image in enumerate(self.tract_images):
            fill_surface_rgb(tract_image, COLORS[19 - int(color_map[index])])

    def analyze(self):
        n_ems, n_fire, n_joint = len(self.med_group), len(self.fire_group), len(self.joint_group)
        if n_ems + n_joint == 0 or n_fire + n_joint == 0:
            self.clear_analysis()
            return

        # Use dedicated units first in each subsystem's indexing, then the shared fleet.
        unit_points = [
            pixel_to_coordinates(sprite.pos)
            for group in (self.med_group, self.fire_group, self.joint_group)
            for sprite in group
        ]
        distances_km = get_distance(self.census_latlong, unit_points) / 1000.0
        ems_columns = np.concatenate((distances_km[:, :n_ems], distances_km[:, n_ems + n_fire:]), axis=1)
        fire_columns = distances_km[:, n_ems:]

        # Synthetic response model: travel at an effective speed, then include a fixed response offset.
        ems = self.services[MED]
        fire = self.services[FIRE]
        t_mat_1 = 60.0 * ems_columns / ems["travel_speed_km_per_hour"]
        t_mat_2 = 60.0 * fire_columns / fire["travel_speed_km_per_hour"]

        hypercube = Three_State_Hypercube({
            "Lambda_1": ems["arrival_rate_per_hour"],
            "Mu_1": ems["service_rate_per_hour"],
            "Lambda_2": fire["arrival_rate_per_hour"],
            "Mu_2": fire["service_rate_per_hour"],
        })
        hypercube.Update_Parameters(
            N=n_ems + n_fire + n_joint,
            N_1=n_ems,
            N_2=n_fire,
            K=len(self.regions),
            pre_list_1=t_mat_1.argsort(axis=1),
            pre_list_2=t_mat_2.argsort(axis=1),
            frac_j_1=self.demand_shares[MED],
            frac_j_2=self.demand_shares[FIRE],
            t_mat_1=t_mat_1,
            t_mat_2=t_mat_2,
        )
        hypercube.Creat_Two_Subsystems()
        hypercube.Linear_Alpha()

        self.rho_e = hypercube.sub1.rho_approx
        self.rho_f = hypercube.sub2.rho_approx
        mrt_1, mrt_2, mrt_1_j, mrt_2_j = hypercube.Get_MRT_Approx_3state()

        ems_offset = ems["response_offset_minutes"]
        fire_offset = fire["response_offset_minutes"]
        self.time_e = mrt_1_j + ems_offset
        self.time_f = mrt_2_j + fire_offset
        self.mean_e = float(mrt_1 + ems_offset)
        self.mean_f = float(mrt_2 + fire_offset)

        self.color_map_e = np.clip(((self.time_e - 4) * 20 / 6).astype(int), 0, 19)
        self.color_map_f = np.clip(((self.time_f - 4) * 20 / 6).astype(int), 0, 19)
        self.apply_indicator_colors()

    def draw_response_overlay(self):
        if self.time_e.size == 0:
            return

        if self.indicator in (0, 1):
            values = self.time_e if self.indicator == 0 else self.time_f
            for tract_image, tract_pos in zip(self.tract_images, self.tract_positions):
                self.display.blit(tract_image, tract_pos)

            self.display.blit(self.bg_tract, (70, 7))
            for value, tract_point in zip(values, self.census_latlong):
                label = self.font.render(f"{value:.2f}", True, BLACK)
                self.display.blit(label, coordinates_to_pixel(tract_point))

        if self.indicator == 0:
            ems_font = self.font_large
            fire_font = self.font_medium
        elif self.indicator == 1:
            ems_font = self.font_medium
            fire_font = self.font_large
        else:
            ems_font = self.font_medium
            fire_font = self.font_medium

        self.display.blit(ems_font.render(f"EMS: {self.mean_e:.2f} min", True, RED), (620, 630))
        self.display.blit(fire_font.render(f"Fire: {self.mean_f:.2f} min", True, BRIGHTBLUE), (620, 670))

    def draw_utilization_overlay(self):
        if self.uti_indicator != 1 or self.rho_e.size == 0 or self.rho_f.size == 0:
            return

        ems_index = 0
        fire_index = 0

        for med in self.med_group:
            text = self.font_medium.render(f"{self.rho_e[ems_index] * 100:.2f}%", True, RED)
            self.display.blit(text, (med.pos[0] - 30, med.pos[1] - 35))
            ems_index += 1

        for fire in self.fire_group:
            text = self.font_medium.render(f"{self.rho_f[fire_index] * 100:.2f}%", True, BRIGHTBLUE)
            self.display.blit(text, (fire.pos[0] - 25, fire.pos[1] + 15))
            fire_index += 1

        for joint in self.joint_group:
            text_e = self.font_medium.render(f"{self.rho_e[ems_index] * 100:.2f}%", True, RED)
            text_f = self.font_medium.render(f"{self.rho_f[fire_index] * 100:.2f}%", True, BRIGHTBLUE)
            self.display.blit(text_e, (joint.pos[0] - 25, joint.pos[1] - 35))
            self.display.blit(text_f, (joint.pos[0] - 25, joint.pos[1] + 15))
            ems_index += 1
            fire_index += 1

    def draw_tokens(self):
        self.med_group.draw(self.display)
        self.fire_group.draw(self.display)
        self.joint_group.draw(self.display)

        if self.selected_token is not None and self.selected_token.alive():
            pygame.draw.rect(self.display, BLACK, self.selected_token.rect.inflate(6, 6), 2)

        if self.drag_kind is not None and self.dragging_sprite is None and self.drag_pos is not None:
            self.display.blit(
                self.token_images[self.drag_kind],
                (self.drag_pos[0] - ICONSIZE // 2, self.drag_pos[1] - ICONSIZE // 2, ICONSIZE, ICONSIZE),
            )

    def draw_controls(self):
        self.display.blit(self.token_images[MED], self.med_pile_rect)
        self.display.blit(self.token_images[FIRE], self.fire_pile_rect)
        self.display.blit(self.token_images[JOINT], self.joint_pile_rect)
        self.display.blit(self.button_images["calculate"], self.cal_rect)
        self.display.blit(self.button_images["example"], self.example_button_rect)
        self.display.blit(self.button_images["clear"], self.clear_button_rect)
        self.display.blit(self.button_images["indicator"], self.indi_button_rect)
        self.display.blit(self.button_images["utilization"], self.uti_button_rect)


    def draw(self):
        self.display.blit(self.base_map, (0, 0))
        self.draw_response_overlay()
        self.draw_utilization_overlay()
        self.draw_tokens()
        self.draw_controls()

    def step(self):
        self.handle_events(pygame.event.get())
        self.draw()
        pygame.display.update()

    def shutdown(self):
        pygame.quit()

    def run(self):
        try:
            self.initialize()
            while self.running:
                self.step()
                self.clock.tick(FPS)
        finally:
            self.shutdown()


def main():
    game = MapHypercubeGame()
    game.run()


if __name__ == "__main__":
    main()
