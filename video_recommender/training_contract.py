"""Contrato explícito del entrenamiento histórico y sus invariantes."""


def validate_training_protocol(protocol):
    """Rechaza un protocolo que no corresponda al algoritmo implementado.

    El protocolo es descriptivo: no permite cambiar hiperparámetros de forma
    implícita ni reinterpretar resultados de una ejecución ya guardada.
    """
    # Valores fijados antes de entrenar; cualquier diferencia invalida el protocolo.
    expected = {
        "seed": 42,
        "classes": {"person": 1, "bicycle": 2, "boat": 9, "horse": 18},
        "optimizer": "Adam lr=0.003 weight_decay=0.0001; full batch; 60 epochs",
        "head": "Linear(960,4); ImageNet MobileNetV3-Large V2 features frozen and eval",
        "checkpoint": "minimum validation cross entropy; first epoch wins ties; no test selection",
    }
    for key, value in expected.items():
        if protocol.get(key) != value:
            raise ValueError("Protocolo incompatible con el entrenamiento: " + key)


def validate_training_state(encoder, before, after, initial_head, final_head):
    """Exige extractor congelado e inalterado y una cabeza que haya cambiado.

    Se ejecuta también con python -O; no depende de sentencias assert.
    """
    # before/after son huellas del extractor; initial_head/final_head, huellas de la cabeza.
    if before != after or initial_head == final_head:
        raise ValueError("El entrenamiento alteró el extractor o no modificó la cabeza")
    # training indica modo entrenamiento; requires_grad, que PyTorch calcularía gradientes.
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("El extractor debe estar congelado y en modo evaluación")
