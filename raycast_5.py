
#pip install pygame numpy numba

import pygame
import math
import sys
import numpy as np
import pygame.surfarray
from numba import njit
import random



# --- IMPOSTAZIONI ---
pygame.init()
sc = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
LARGHEZZA, ALTEZZA = sc.get_size()
finestra = pygame.display.set_mode((LARGHEZZA, ALTEZZA))
print("Risoluzione schermo:", LARGHEZZA, "x", ALTEZZA)

FOV = math.pi / 3
MEZZO_FOV = FOV / 2
NUM_RAGGI = LARGHEZZA // 8
DELTA_ANGOLO = FOV / NUM_RAGGI
DISTANZA_PROIEZIONE = (LARGHEZZA // 2) / math.tan(MEZZO_FOV)
SCALA = LARGHEZZA // NUM_RAGGI
RENDER_DISTANCE = 800
TILE = 100


bob_ampiezza = 10       # Quanto si muove su/giù        BOBBING
bob_velocità = 0.08     # Velocità l’effetto            BOBBING
bob_tempo = 0.0



# --- MAPPA ---
def generate_maze_dfs(rows, cols):
    maze = np.ones((rows, cols), dtype=np.int8)
    directions = [(0, 2), (0, -2), (2, 0), (-2, 0)]

    def is_valid(x, y):
        return 0 < x < rows-1 and 0 < y < cols-1

    def carve(x, y):
        maze[x, y] = 0
        random.shuffle(directions)
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if is_valid(nx, ny) and maze[nx, ny] == 1:
                maze[x + dx//2, y + dy//2] = 0  # no stanze chiuse
                carve(nx, ny)


    # Partiamo dall'entrata
    carve(1, 1)

    # entrata e uscita
    maze[1, 1] = 0
    maze[rows-2, cols-2] = 0
    return maze

# Genera il labirinto
MAPPA = generate_maze_dfs(35, 35) #dimensioni mappa   !!! DISPARI !!!


# mappa per i test del nemico 
MAPPA_test = np.array([
    [1,1,1,1,1,1,1,1,1],
    [1,0,0,1,0,0,0,0,1],
    [1,0,0,1,0,0,0,0,1],
    [1,0,0,1,0,0,0,0,1],
    [1,0,0,0,0,0,0,0,1],
    [1,1,1,1,1,1,1,1,1],
], dtype=np.int8)





#--- GIOCATORE ---
player_x, player_y = TILE + TILE//2, TILE + TILE//2
player_angolo = 0
velocità = 0
BUFFER = 30 #distanza da tenere dal muro

#--- TEXTURE MURO ---
texture_muro = pygame.image.load("raycasting/texture/bricks.png").convert_alpha()

# --- TEXTURE CIELO E PAVIMENTO ---
hres = 240
halfvres = 150
mod = hres / 60  # scala FOV
frame = np.zeros((hres, halfvres*2, 3), dtype=np.float32)

sky_img = pygame.image.load('raycasting/texture/sky.jpg')
floor_img = pygame.image.load('raycasting/texture/floor.jpg')

sky = pygame.surfarray.array3d(pygame.transform.scale(sky_img, (360, halfvres*2))) / 255
floor = pygame.surfarray.array3d(floor_img) / 255




#--- FUNZIONI ---
@njit()
def new_frame(posx, posy, rot, frame, sky, floor, hres, halfvres, mod):
    for i in range(hres):
        rot_i = rot + np.deg2rad(i / mod - 30)
        sin, cos, cos2 = np.sin(rot_i), np.cos(rot_i), np.cos(np.deg2rad(i / mod - 30))
        frame[i][:] = sky[int(np.rad2deg(rot_i) % 359)][:]
        for j in range(halfvres):
            n = (halfvres / (halfvres - j)) / cos2
            x, y = posx + cos * n, posy + sin * n
            xx, yy = int(x * 2 % 1 * 99), int(y * 2 % 1 * 99)
            shade = 0.2 + 0.8 * (1 - j / halfvres)
            frame[i][halfvres * 2 - j - 1] = shade * floor[xx][yy]
    return frame




#--- CALCOLO RAGGI --- 
@njit(fastmath=True, cache=True)
def calcola_raggi(px, py, pa, NUM_RAGGI, DELTA_ANGOLO, MEZZO_FOV, MAPPA, TILE):
    risultati = np.zeros((NUM_RAGGI, 3), dtype=np.float32)  # distanza, wall_x, lato
    start_angolo = pa - MEZZO_FOV

    for raggio in range(NUM_RAGGI):
        angolo_corrente = start_angolo + raggio * DELTA_ANGOLO
        sin_a = math.sin(angolo_corrente)
        cos_a = math.cos(angolo_corrente)

        x_map = int(px // TILE)
        y_map = int(py // TILE)

        delta_dist_x = abs(1 / cos_a) if cos_a != 0 else 1e30
        delta_dist_y = abs(1 / sin_a) if sin_a != 0 else 1e30

        if cos_a < 0:
            step_x = -1
            side_dist_x = (px / TILE - x_map) * delta_dist_x
        else:
            step_x = 1
            side_dist_x = (x_map + 1.0 - px / TILE) * delta_dist_x

        if sin_a < 0:
            step_y = -1
            side_dist_y = (py / TILE - y_map) * delta_dist_y
        else:
            step_y = 1
            side_dist_y = (y_map + 1.0 - py / TILE) * delta_dist_y

        hit = False
        side = 0

        while not hit:
            if side_dist_x < side_dist_y:
                side_dist_x += delta_dist_x
                x_map += step_x
                side = 0
            else:
                side_dist_y += delta_dist_y
                y_map += step_y
                side = 1

            if MAPPA[y_map, x_map] == 1:
                hit = True

        if side == 0:
            distanza = (x_map - px / TILE + (1 - step_x) / 2) / cos_a
            wall_x = py / TILE + distanza * sin_a
        else:
            distanza = (y_map - py / TILE + (1 - step_y) / 2) / sin_a
            wall_x = px / TILE + distanza * cos_a

        wall_x -= math.floor(wall_x)
        distanza *= TILE
        distanza *= math.cos(pa - angolo_corrente)

        risultati[raggio, 0] = distanza
        risultati[raggio, 1] = wall_x
        risultati[raggio, 2] = side

    return risultati




def raycast(sc):
    risultati = calcola_raggi(player_x, player_y, player_angolo, NUM_RAGGI, DELTA_ANGOLO, MEZZO_FOV, MAPPA, TILE)
    texture_w, texture_h = texture_muro.get_size()

    #--- DEPTH BUFFER ---
    depth_buffer = np.zeros(NUM_RAGGI, dtype=np.float32)

    for raggio in range(NUM_RAGGI):
        distanza, wall_x, side = risultati[raggio]
        distanza = max(5.0, float(distanza))

        depth_buffer[raggio] = distanza  # SALVA DISTANZA MURO

        altezza = (TILE * DISTANZA_PROIEZIONE) / distanza
        altezza = max(1.0, altezza)

        tex_x = int(wall_x * texture_w) % texture_w

        slice_surface = texture_muro.subsurface(tex_x, 0, 1, texture_h)
        slice_surface = pygame.transform.scale(slice_surface, (SCALA, int(altezza)))

        # Ombreggiatura
        fattore_lum = max(0.2, min(1.0, 300 / (distanza + 1)))
        if fattore_lum < 1.0:
            dark_overlay = pygame.Surface(slice_surface.get_size())
            dark_overlay.fill((0, 0, 0))
            dark_overlay.set_alpha(int(255 * (1 - fattore_lum)))
            slice_surface.blit(dark_overlay, (0, 0))

        x_dest = int(raggio * SCALA)
        y_dest = int((ALTEZZA // 2) - altezza // 2)

        sc.blit(slice_surface, (x_dest, y_dest + offset_y))

    return depth_buffer






#--- FUNZIONE MAPPA ---
def disegna_minimappa(sc):

    bordo_pct = 0.05  # 5% di margine su ogni lato

    # Calcolo dimensioni mappa basate sullo schermo
    screen_w, screen_h = sc.get_size()
    bordo_x = screen_w * bordo_pct
    bordo_y = screen_h * bordo_pct

    scala_x = (screen_w - 2 * bordo_x) / (len(MAPPA[0]) * TILE)
    scala_y = (screen_h - 2 * bordo_y) / (len(MAPPA) * TILE)
    scala_mappa = min(scala_x, scala_y)

    mappa_w = int(len(MAPPA[0]) * TILE * scala_mappa)
    mappa_h = int(len(MAPPA) * TILE * scala_mappa)

    # Superficie mappa
    mappa_superficie = pygame.Surface((mappa_w, mappa_h))
    mappa_superficie.fill((30, 30, 30))


    colore_muro = (60, 60, 60)
    colore_giocatore = (255, 50, 50)

    # Disegna muri
    for j, riga in enumerate(MAPPA):
        for i, val in enumerate(riga):
            if val == 1:
                rect = (i * TILE * scala_mappa, j * TILE * scala_mappa,
                        TILE * scala_mappa, TILE * scala_mappa)
                pygame.draw.rect(mappa_superficie, colore_muro, rect)

    # Giocatore
    px = player_x * scala_mappa
    py = player_y * scala_mappa
    pygame.draw.circle(mappa_superficie, colore_giocatore, (int(px), int(py)), max(5, int(5 * scala_mappa)))

    # Direzione
    linea_x = px + math.cos(player_angolo) * 15 * scala_mappa
    linea_y = py + math.sin(player_angolo) * 15 * scala_mappa
    pygame.draw.line(mappa_superficie, (255, 255, 0), (px, py), (linea_x, linea_y), 2)


    offset_x = (screen_w - mappa_w) // 2
    offset_y = (screen_h - mappa_h) // 2
    sc.blit(mappa_superficie, (offset_x, offset_y))






# Carica tutte le immagini della camminata del nemico in una lista
nemico_sprites = [
    pygame.image.load(f"raycasting/texture/nemico_{i}.png").convert_alpha()
    for i in range(4)  # supponendo 4 frame di animazione
]

nemici = [
    {
        "x": 5 * TILE,
        "y": 3 * TILE,
        "vel": 2,
        "visione": 600,
        "sprites": nemico_sprites,
        "frame_index": 0,
        "frame_timer": 0,
        "frame_delay": 5,  # numero di frame per cambio immagine
    }
]



# visualizzazione nemico
def disegna_nemico(sc, nm, px, py, pa, depth_buffer):
    dx = nm["x"] - px
    dy = nm["y"] - py
    distanza = math.hypot(dx, dy)

    angolo = math.atan2(dy, dx) - pa

    while angolo < -math.pi:
        angolo += 2 * math.pi
    while angolo > math.pi:
        angolo -= 2 * math.pi

    if abs(angolo) > MEZZO_FOV:
        return

    altezza = int((TILE * DISTANZA_PROIEZIONE) / max(1, distanza))
    larghezza = altezza

    x_schermo = int((angolo / FOV) * LARGHEZZA + LARGHEZZA / 2)
    y_schermo = ALTEZZA // 2 - altezza // 2

    raggio = int(x_schermo / SCALA)
    if 0 <= raggio < NUM_RAGGI:
        if depth_buffer[raggio] < distanza:
            return

    # Prendi lo sprite corrente
    sprite = nm["sprites"][nm["frame_index"]]
    sprite = pygame.transform.scale(sprite, (larghezza, altezza))
    sc.blit(sprite, (x_schermo - larghezza // 2, y_schermo + offset_y))







#--- vista nemico ---
def nemico_vede_giocatore(ex, ey, px, py, MAPPA, TILE):
    dx = px - ex
    dy = py - ey
    distanza = math.hypot(dx, dy)

    passi = int(distanza / 10)
    if passi <= 0:
        return True

    for i in range(passi):
        t = i / passi
        x = ex + dx * t
        y = ey + dy * t

        if MAPPA[int(y // TILE)][int(x // TILE)] == 1:
            return False

    return True




#--- inseguimento ---
def aggiorna_nemico(nemico, px, py, MAPPA, TILE):
    ex, ey = nemico["x"], nemico["y"]
    dx = px - ex
    dy = py - ey
    dist = math.hypot(dx, dy)

    # Se è troppo lontano non vede
    if dist > nemico["visione"]:
        return

    # Controllo linea di vista
    if not nemico_vede_giocatore(ex, ey, px, py, MAPPA, TILE):
        return

    # Se vede insegue
    nx = dx / dist
    ny = dy / dist

    vel = nemico["vel"]

    # Collisione coi muri
    if MAPPA[int((ey + ny*vel) // TILE)][int(ex // TILE)] == 0:
        nemico["y"] += ny * vel
    if MAPPA[int(ey // TILE)][int((ex + nx*vel) // TILE)] == 0:
        nemico["x"] += nx * vel





#--- schermata game over ---
def game_over_screen(sc):
    font = pygame.font.Font(None, 120)
    small_font = pygame.font.Font(None, 50)

    testo = font.render("GAME OVER", True, (255, 0, 0))
    testo2 = small_font.render("Premi INVIO per uscire", True, (255, 255, 255))

    rect = testo.get_rect(center=(LARGHEZZA//2, ALTEZZA//2 - 50))
    rect2 = testo2.get_rect(center=(LARGHEZZA//2, ALTEZZA//2 + 50))

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
                pygame.quit()
                sys.exit()

        sc.fill((0, 0, 0))
        sc.blit(testo, rect)
        sc.blit(testo2, rect2)
        pygame.display.flip()






#--- LOOP PRINCIPALE ---

clock = pygame.time.Clock()
running = True

# Nascondi il cursore e centralo all'inizio
pygame.mouse.set_visible(False)
pygame.event.set_grab(True)

bob_ampiezza = 10
bob_velocità = 0.08
bob_tempo = 10

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    # MOVIMENTO VISUALE CON IL MOUSE 
    mouse_x, _ = pygame.mouse.get_pos()
    centro_x = LARGHEZZA // 2
    dx = mouse_x - centro_x
    player_angolo += dx * 0.003
    pygame.mouse.set_pos((centro_x, ALTEZZA // 2))

    #  HEAD BOBBING 
    tasti = pygame.key.get_pressed()
    si_muove = (
        tasti[pygame.K_w] or 
        tasti[pygame.K_s] or 
        tasti[pygame.K_a] or 
        tasti[pygame.K_d]
    )
    if si_muove:
        bob_tempo += bob_velocità
    else:
        bob_tempo *= 0.9
    offset_y = math.sin(bob_tempo) * bob_ampiezza

    #  DISEGNA CIELO E PAVIMENTO 
    frame = new_frame(player_x / 150, player_y / 150, player_angolo,
                      frame, sky, floor, hres, halfvres, mod)
    surf = pygame.surfarray.make_surface(frame * 255)
    surf = pygame.transform.scale(surf, (LARGHEZZA, ALTEZZA))
    finestra.blit(surf, (0, offset_y))

    #  DISEGNA MURI 
    depth_buffer = raycast(finestra)

    #  AGGIORNA E DISEGNA NEMICI 
    for nm in nemici:
    # Aggiorna animazione
        nm["frame_timer"] += 1
    if nm["frame_timer"] >= nm["frame_delay"]:
        nm["frame_timer"] = 0
        nm["frame_index"] = (nm["frame_index"] + 1) % len(nm["sprites"])

    aggiorna_nemico(nm, player_x, player_y, MAPPA, TILE)
    disegna_nemico(sc, nm, player_x, player_y, player_angolo, depth_buffer)

    distanza = math.hypot(nm["x"] - player_x, nm["y"] - player_y)
    if distanza < 60:
        game_over_screen(sc)

        #  COLLISIONE (GAME OVER)
        distanza = math.hypot(nm["x"] - player_x, nm["y"] - player_y)
        if distanza < 60:  # range in cui il mostro ti prende
            game_over_screen(finestra)

    # --- MOVIMENTO GIOCATORE ---
    velocità = 6 if tasti[pygame.K_LSHIFT] else 3

    if tasti[pygame.K_w]:
        nx = player_x + velocità * math.cos(player_angolo)
        ny = player_y + velocità * math.sin(player_angolo)
        if MAPPA[int((ny + math.sin(player_angolo) * BUFFER) // TILE)][
            int((nx + math.cos(player_angolo) * BUFFER) // TILE)
        ] == 0:
            player_x, player_y = nx, ny

    if tasti[pygame.K_s]:
        nx = player_x - velocità * math.cos(player_angolo)
        ny = player_y - velocità * math.sin(player_angolo)
        if MAPPA[int((ny - math.sin(player_angolo) * BUFFER) // TILE)][
            int((nx - math.cos(player_angolo) * BUFFER) // TILE)
        ] == 0:
            player_x, player_y = nx, ny

    if tasti[pygame.K_d]:
        nx = player_x - velocità * math.sin(player_angolo)
        ny = player_y + velocità * math.cos(player_angolo)
        if MAPPA[int((ny + math.sin(player_angolo) * BUFFER) // TILE)][
            int((nx - math.cos(player_angolo) * BUFFER) // TILE)
        ] == 0:
            player_x, player_y = nx, ny

    if tasti[pygame.K_a]:
        nx = player_x + velocità * math.sin(player_angolo)
        ny = player_y - velocità * math.cos(player_angolo)
        if MAPPA[int((ny - math.sin(player_angolo) * BUFFER) // TILE)][
            int((nx + math.cos(player_angolo) * BUFFER) // TILE)
        ] == 0:
            player_x, player_y = nx, ny

    #  DISEGNA MINIMAPPA
    if tasti[pygame.K_TAB] and not tasti[pygame.K_LSHIFT]:
        disegna_minimappa(finestra)

    pygame.display.flip()

    #  FRAMERATE 
    clock.tick(120) 



