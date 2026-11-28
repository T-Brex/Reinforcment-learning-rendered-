"""Pygame helpers for fullscreen training and neural-network inspection."""
import numpy as np

from environment import VISION_RAY_ANGLES_DEGREES


CORE_INPUT_NAMES = (
    "Posizione agente X", "Posizione agente Y",
    "Velocita agente X", "Velocita agente Y",
    "Posizione target X", "Posizione target Y",
    "Velocita target X", "Velocita target Y",
    "Distanza ostacolo", "Larghezza ostacolo", "Altezza ostacolo",
    "Tipo ostacolo", "Agente a terra", "Agente accovacciato",
    "Tesoro delta X", "Tesoro delta Y", "Tesoro disponibile",
)
CORE_INPUT_DESCRIPTIONS = (
    "Posizione orizzontale normalizzata: 0 a sinistra, 1 a destra.",
    "Posizione verticale normalizzata: 0 in alto, 1 in basso.",
    "Velocita orizzontale divisa per la velocita massima dell'agente.",
    "Velocita verticale divisa per la velocita massima del salto.",
    "Posizione orizzontale del bersaglio, normalizzata sul mondo.",
    "Posizione verticale del bersaglio, normalizzata sul mondo.",
    "Velocita orizzontale del bersaglio, normalizzata rispetto a 5.",
    "Velocita verticale del bersaglio, normalizzata rispetto a 5.",
    "Distanza orizzontale dall'ostacolo piu vicino, divisa per la larghezza.",
    "Larghezza dell'ostacolo piu vicino, divisa per la larghezza del mondo.",
    "Altezza dell'ostacolo piu vicino, divisa per la larghezza del mondo.",
    "Tipo di ostacolo diviso per 4: barriera, alta, soffitto o buco.",
    "1 se l'agente e a terra, altrimenti 0.",
    "1 se l'agente e accovacciato, altrimenti 0.",
    "Distanza orizzontale relativa dal tesoro, divisa per la larghezza.",
    "Distanza verticale relativa dal tesoro, divisa per l'altezza.",
    "1 se il tesoro e ancora disponibile, altrimenti 0.",
)


def create_fullscreen_scene(pygame):
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    screen_width, screen_height = screen.get_size()
    panel_width = min(max(int(screen_width * 0.38), 360), int(screen_width * 0.52))
    world_view_width = screen_width - panel_width
    scale = screen_height / 600.0
    world_width = max(400, int(round(world_view_width / scale)))
    scene = pygame.Surface((world_width, 600))
    return screen, scene, world_view_width


def draw_fullscreen_scene(pygame, screen, scene, world_view_width, env,
                          font, episode, algorithm):
    env.render(scene, font, episode, algorithm, flip=False)
    pygame.transform.smoothscale(
        scene, (world_view_width, screen.get_height()), screen.subsurface(
            (0, 0, world_view_width, screen.get_height())))


def network_parameters(model):
    layers = [layer for layer in model if hasattr(layer, "weight")]
    weights = [layer.weight.detach().cpu().numpy().copy() for layer in layers]
    biases = [
        layer.bias.detach().cpu().numpy().copy()
        if layer.bias is not None else np.zeros(layer.weight.shape[0], dtype=np.float32)
        for layer in layers
    ]
    return weights, biases


def dqn_action_labels(action_vectors):
    horizontal_names = {-1.0: "SX", 0.0: "FERMO", 1.0: "DX"}
    vertical_names = {
        -1.0: "salto alto",
        -0.6: "salto medio",
        0.0: "neutro",
        1.0: "accov.",
    }
    return [
        f"{horizontal_names[round(float(horizontal), 1)]} / "
        f"{vertical_names[round(float(vertical), 1)]}"
        for horizontal, vertical in action_vectors
    ]


def new_inspector_state(algorithm):
    return {
        "network": "q" if algorithm.lower() == "dqn" else "policy",
        "view": "weights",
        "selected": None,
        "hovered": None,
        "scroll": 0,
        "panel_rect": None,
        "graph_rect": None,
    }


def handle_inspector_event(pygame, event, inspector, algorithm):
    if event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
        if algorithm.lower() == "ppo":
            inspector["network"] = (
                "value" if inspector["network"] == "policy" else "policy")
            inspector["selected"] = None
            inspector["scroll"] = 0
    elif event.type == pygame.KEYDOWN and event.key == pygame.K_v:
        inspector["view"] = (
            "values" if inspector["view"] == "weights" else "weights")
        inspector["scroll"] = 0
    elif event.type == pygame.MOUSEWHEEL:
        panel_rect = inspector.get("panel_rect")
        if panel_rect and panel_rect.collidepoint(pygame.mouse.get_pos()):
            inspector["scroll"] = max(0, inspector["scroll"] - event.y * 4)
    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
        graph_rect = inspector.get("graph_rect")
        if graph_rect and graph_rect.collidepoint(event.pos):
            inspector["selected"] = inspector.get("hovered")
            inspector["scroll"] = 0


def _input_names():
    rays = [
        f"Raggio {index + 1} ({angle:+.0f} gradi)"
        for index, angle in enumerate(VISION_RAY_ANGLES_DEGREES)
    ]
    return [*CORE_INPUT_NAMES, *rays, "Vita agente"]


def _source_name(layer_index, neuron_index, output_labels):
    if layer_index == 0:
        names = _input_names()
        if neuron_index < len(names):
            return names[neuron_index]
    elif layer_index == 3 and neuron_index < len(output_labels):
        return output_labels[neuron_index]
    else:
        return f"H{layer_index}[{neuron_index:03d}]"
    return f"input[{neuron_index}]"


def _compact_source_name(layer_index, neuron_index):
    if layer_index == 0:
        names = [
            "Ag.X", "Ag.Y", "Vel.Ag.X", "Vel.Ag.Y", "Target.X", "Target.Y",
            "Vel.Tgt.X", "Vel.Tgt.Y", "Ost.Dist", "Ost.Larg", "Ost.Alt",
            "Ost.Tipo", "A terra", "Accov.", "Tes.X", "Tes.Y", "Tesoro",
            *[f"R{index + 1}({angle:+.0f})"
              for index, angle in enumerate(VISION_RAY_ANGLES_DEGREES)],
            "Vita",
        ]
        if neuron_index < len(names):
            return names[neuron_index]
    return f"H{layer_index}[{neuron_index:03d}]"


def _input_descriptions():
    rays = [
        f"Distanza dal raggio {index + 1} ({angle:+.0f} gradi), divisa per la portata."
        for index, angle in enumerate(VISION_RAY_ANGLES_DEGREES)
    ]
    return [
        *CORE_INPUT_DESCRIPTIONS, *rays,
        "Punti vita residui divisi per la vita massima.",
    ]


def _wrap_text(text, font, max_width):
    lines = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if current and font.size(candidate)[0] > max_width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def _draw_neuron_details(pygame, screen, font, rect, layers, layer_names,
                         weights, biases, selected, output_labels, inspector):
    pygame.draw.rect(screen, (17, 24, 36), rect, border_radius=4)
    pygame.draw.rect(screen, (63, 78, 98), rect, 1, border_radius=4)
    padding = 10
    line_height = max(13, min(19, font.get_height() + 2))

    output_font = pygame.font.Font(None, max(9, min(12, rect.width // 25)))
    output_line_height = max(10, output_font.get_height() + 1)
    output_columns = 2 if len(output_labels) > 6 and rect.width >= 250 else 1
    output_rows = (len(output_labels) + output_columns - 1) // output_columns
    output_title = output_font.render("NEURONE OUTPUT -> AZIONE", True, (230, 236, 247))
    screen.blit(output_title, (rect.x + padding, rect.y + 5))
    output_top = rect.y + 5 + output_title.get_height() + 2
    output_cell_width = (rect.width - padding * 2) // output_columns
    output_area = pygame.Rect(
        rect.x + padding, output_top,
        rect.width - padding * 2, output_rows * output_line_height)
    screen.set_clip(output_area)
    for output_index, label in enumerate(output_labels):
        column = output_index // output_rows
        row = output_index % output_rows
        value = float(layers[-1][output_index])
        text = output_font.render(
            f"O{output_index:02d} {label} {value:+.2f}",
            True, (255, 206, 117))
        screen.blit(text, (
            output_area.x + column * output_cell_width,
            output_area.y + row * output_line_height))
    screen.set_clip(None)

    details_top = output_area.bottom + 5
    layer_index, neuron_index = selected
    values = layers[layer_index]
    selected_value = float(values[neuron_index])
    title = _source_name(layer_index, neuron_index, output_labels)
    heading = font.render(
        f"{layer_names[layer_index]}[{neuron_index}]  valore {selected_value:+.5f}",
        True, (255, 213, 123))
    screen.blit(heading, (rect.x + padding, details_top))
    content_top = details_top + line_height + 3

    if layer_index == 0:
        description = font.render(title, True, (190, 211, 231))
        screen.blit(description, (rect.x + padding, content_top))
        content_top += line_height + 3
        for line in _wrap_text(
                _input_descriptions()[neuron_index], font,
                rect.width - padding * 2):
            screen.blit(font.render(line, True, (155, 177, 200)),
                        (rect.x + padding, content_top))
            content_top += line_height

        if inspector["view"] == "weights":
            input_value = selected_value
            rows = [
                f"H1[{index:03d}] w {float(weight):+.5f}  "
                f"x {input_value:+.3f} = {float(weight * input_value):+.4f}"
                for index, weight in enumerate(weights[0][:, neuron_index])
            ]
            title_text = "Pesi uscenti dall'input verso H1"
        else:
            rows = [
                f"{_source_name(0, index, output_labels)}  {float(value):+.5f}"
                for index, value in enumerate(values)
            ]
            title_text = "Valori di tutti gli input"
    else:
        if layer_index == len(layers) - 1:
            description = font.render(title, True, (190, 211, 231))
            screen.blit(description, (rect.x + padding, content_top))
            content_top += line_height + 4
        neuron_bias = float(biases[layer_index - 1][neuron_index])
        activation = "ReLU" if layer_index < len(layers) - 1 else "uscita rete"
        formula = font.render(
            f"bias {neuron_bias:+.5f} | attivazione {activation}",
            True, (155, 177, 200))
        screen.blit(formula, (rect.x + padding, content_top))
        content_top += line_height + 4

        if inspector["view"] == "values":
            rows = [
                f"{_source_name(layer_index, index, output_labels)}  "
                f"{float(value):+.5f}"
                for index, value in enumerate(values)
            ]
            title_text = "Valori di tutti i neuroni"
        else:
            source_values = layers[layer_index - 1]
            rows = []
            for index, (source_value, weight) in enumerate(zip(
                    source_values, weights[layer_index - 1][neuron_index])):
                contribution = float(source_value * weight)
                rows.append(
                    f"{_compact_source_name(layer_index - 1, index)}  "
                    f"x {float(source_value):+.3f}  "
                    f"w {float(weight):+.5f}  "
                    f"= {contribution:+.4f}"
                )
            title_text = "Pesi entranti: attivazione x peso"
    title_surface = font.render(title_text, True, (190, 211, 231))
    screen.blit(title_surface, (rect.x + padding, content_top))
    content_top += line_height + 3
    content_rect = pygame.Rect(
        rect.x + padding, content_top, rect.width - padding * 2,
        rect.bottom - content_top - padding)
    if content_rect.height <= 0:
        return

    row_height = line_height
    visible_rows = max(1, content_rect.height // row_height)
    max_scroll = max(0, len(rows) - visible_rows)
    inspector["scroll"] = min(inspector["scroll"], max_scroll)
    screen.set_clip(content_rect)
    for row_index, text in enumerate(
            rows[inspector["scroll"]:inspector["scroll"] + visible_rows]):
        color = (207, 218, 231) if row_index % 2 == 0 else (155, 177, 200)
        surface = font.render(text, True, color)
        screen.blit(surface, (content_rect.x, content_rect.y + row_index * row_height))
    screen.set_clip(None)
    screen.blit(font.render(
        f"{min(len(rows), inspector['scroll'] + visible_rows)}/{len(rows)}",
        True, (132, 151, 174)),
        (rect.right - 58, rect.bottom - line_height - 3))


def draw_activation_panel(pygame, screen, font, activations, algorithm, rect,
                          weights=None, biases=None, inspector=None,
                          output_labels=None):
    panel = pygame.Rect(rect)
    pygame.draw.rect(screen, (23, 29, 43), panel, border_radius=6)
    pygame.draw.rect(screen, (63, 78, 98), panel, 1, border_radius=6)
    if inspector is None:
        inspector = new_inspector_state(algorithm)
    inspector["panel_rect"] = panel
    header_font = pygame.font.Font(None, max(14, min(24, panel.width // 17)))
    header = f"ISPEZIONE NEURONI - {inspector['network'].upper()}"
    screen.blit(header_font.render(header, True, (230, 236, 247)),
                (panel.x + 12, panel.y + 8))
    help_text = "V: valori/pesi | click: seleziona | rotella: scorri"
    help_font = pygame.font.Font(None, max(10, min(16, panel.width // 34)))
    screen.blit(help_font.render(help_text, True, (155, 169, 190)),
                (panel.x + 12, panel.y + 10 + header_font.get_height()))
    help_lines = 1
    if algorithm.lower() == "ppo":
        screen.blit(help_font.render(
            "TAB: passa tra rete policy e rete valore",
            True, (155, 169, 190)),
            (panel.x + 12, panel.y + 10 + header_font.get_height() + help_font.get_height()))
        help_lines += 1

    if not activations:
        screen.blit(font.render("In attesa della prima azione", True, (155, 169, 190)),
                    (panel.x + 12, panel.y + 48))
        return

    layers = [np.asarray(layer, dtype=np.float32).reshape(-1) for layer in activations]
    if output_labels is None or len(output_labels) != len(layers[-1]):
        output_labels = [f"uscita {index}" for index in range(len(layers[-1]))]
    if weights is None:
        weights = []
    if biases is None:
        biases = []
    while len(weights) < len(layers) - 1:
        weights.append(np.zeros((len(layers[len(weights) + 1]), len(layers[len(weights)])),
                                dtype=np.float32))
    while len(biases) < len(layers) - 1:
        biases.append(np.zeros(len(layers[len(biases) + 1]), dtype=np.float32))

    output_name = (
        "Q" if algorithm.lower() == "dqn" else
        "valore" if inspector["network"] == "value" else "policy"
    )
    layer_names = ["input", "nascosto 1", "nascosto 2", output_name]
    graph_top = (
        panel.y + 18 + header_font.get_height()
        + help_font.get_height() * help_lines)
    graph_rect = pygame.Rect(
        panel.x + 8, graph_top, max(125, int(panel.width * 0.44) - 12),
        panel.height - (graph_top - panel.y) - 12)
    details_rect = pygame.Rect(
        graph_rect.right + 8, graph_top,
        panel.right - graph_rect.right - 12, graph_rect.height)
    inspector["graph_rect"] = graph_rect
    small_font = pygame.font.Font(None, max(10, min(14, graph_rect.width // 15)))
    details_font = pygame.font.Font(
        None, max(10, min(16, details_rect.width // 22)))

    left = graph_rect.x + 20
    right = graph_rect.right - 18
    centers_x = np.linspace(left, right, len(layers)).astype(int)
    top = graph_rect.y + 35
    bottom = graph_rect.bottom - 22
    best_output = int(np.argmax(layers[-1])) if algorithm.lower() == "dqn" else -1
    mouse_x, mouse_y = pygame.mouse.get_pos()
    hovered = None
    column_width = max(6, min(16, int((right - left) / (len(layers) * 2))))

    for layer_index, (values, center_x) in enumerate(zip(layers, centers_x)):
        short_name = ("IN" if layer_index == 0 else
                      f"H{layer_index}" if layer_index < 3 else output_name[:3].upper())
        heading = small_font.render(
            f"{short_name} {len(values)}", True, (205, 216, 228))
        screen.blit(heading, heading.get_rect(center=(center_x, graph_rect.y + 17)))
        spacing = (bottom - top) / max(1, len(values) - 1)
        radius = max(1, min(6, int(spacing * 0.4)))
        active = np.abs(values) > 0.05 if layer_index == 0 else values > 0.05
        scale = max(float(np.percentile(np.abs(values), 95)), 1e-6)

        for neuron_index, value in enumerate(values):
            y = int(round(top + neuron_index * spacing))
            intensity = float(np.clip(abs(value) / scale, 0.0, 1.0))
            if layer_index == 0 and value < -0.05:
                color = (int(34 + 55 * intensity), int(70 + 80 * intensity), int(110 + 105 * intensity))
            elif active[neuron_index]:
                color = (int(30 + 70 * intensity), int(87 + 150 * intensity), int(71 + 95 * intensity))
            else:
                color = (48, 57, 70)
            if layer_index == len(layers) - 1 and neuron_index == best_output:
                color = (255, 190, 75)
            pygame.draw.circle(screen, color, (int(center_x), y), radius)
            pygame.draw.circle(screen, (78, 94, 112), (int(center_x), y), radius, 1)
        if (abs(mouse_x - center_x) <= column_width
                and top - spacing / 2 <= mouse_y <= bottom + spacing / 2):
            nearest_neuron = int(round((mouse_y - top) / spacing))
            hovered = (layer_index, int(np.clip(nearest_neuron, 0, len(values) - 1)))

    inspector["hovered"] = hovered
    selected = hovered or inspector.get("selected")
    if selected is None:
        selected = (len(layers) - 1, best_output if best_output >= 0 else 0)
    _draw_neuron_details(
        pygame, screen, details_font, details_rect, layers, layer_names,
        weights, biases, selected, output_labels, inspector)


def draw_training_charts(pygame, screen, rect, rows, current_reward,
                         current_caught, loss_history):
    panel = pygame.Rect(rect)
    pygame.draw.rect(screen, (17, 24, 36), panel, border_radius=5)
    pygame.draw.rect(screen, (63, 78, 98), panel, 1, border_radius=5)
    reward_values = [float(row["reward"]) for row in rows] + [float(current_reward)]
    caught_values = [float(row["caught"]) for row in rows] + [float(current_caught)]
    loss_values = [float(value) for value in loss_history[-500:]]
    charts = (
        ("Reward / epoca", reward_values, (95, 183, 255)),
        ("Target presi", caught_values, (105, 220, 150)),
        ("Loss", loss_values, (255, 190, 75)),
    )
    gap = 7
    chart_width = (panel.width - gap * 4) // 3
    title_font = pygame.font.Font(None, max(13, min(20, panel.height // 9)))
    for chart_index, (title, values, color) in enumerate(charts):
        x = panel.x + gap + chart_index * (chart_width + gap)
        chart = pygame.Rect(x, panel.y + gap, chart_width, panel.height - gap * 2)
        pygame.draw.rect(screen, (23, 31, 45), chart, border_radius=3)
        screen.blit(title_font.render(title, True, (210, 220, 232)),
                    (chart.x + 6, chart.y + 4))
        if not values:
            continue
        plot = pygame.Rect(
            chart.x + 8, chart.y + title_font.get_height() + 10,
            chart.width - 16, max(12, chart.height - title_font.get_height() - 20))
        pygame.draw.line(screen, (75, 89, 107), (plot.left, plot.bottom), (plot.right, plot.bottom), 1)
        visible = np.asarray(values[-100:], dtype=np.float32)
        minimum = float(np.min(visible))
        maximum = float(np.max(visible))
        if maximum - minimum < 1e-6:
            minimum -= 1.0
            maximum += 1.0
        latest_label = title_font.render(
            f"{float(visible[-1]):+.2f}", True, color)
        screen.blit(latest_label, (
            chart.right - latest_label.get_width() - 6, chart.y + 4))

        def points_for(series):
            return [
                (
                    int(plot.left + index * plot.width / max(1, len(series) - 1)),
                    int(plot.bottom - (float(value) - minimum) / (maximum - minimum) * plot.height),
                )
                for index, value in enumerate(series)
            ]

        if chart_index == 0 and len(visible) > 1:
            moving_average = np.array([
                np.mean(visible[max(0, index - 9):index + 1])
                for index in range(len(visible))
            ])
            pygame.draw.lines(screen, (255, 190, 75), False,
                              points_for(moving_average), 2)
        if len(visible) > 1:
            pygame.draw.lines(screen, color, False, points_for(visible), 2)
        else:
            pygame.draw.circle(screen, color, points_for(visible)[0], 3)
