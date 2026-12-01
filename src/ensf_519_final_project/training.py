import torch


@torch.no_grad()
def evaluate_model(model, eval_loader, device):
    model.to(device)
    model.eval()
    total_eval_loss = 0.0
    total_target_tokens = 0

    for batch in eval_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model.bart_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        target_tokens = labels.ne(-100).sum().item()
        total_eval_loss += loss.item() * target_tokens
        total_target_tokens += target_tokens

    if total_target_tokens == 0:
        raise ValueError("Evaluation loader is empty or contains no target tokens.")

    return total_eval_loss / total_target_tokens


def train_model(model, train_loader, eval_loader, optimizer, scheduler, num_epochs, device):
    if num_epochs < 1:
        raise ValueError("num_epochs must be at least 1.")

    model.to(device)
    train_loss_history = []
    eval_loss_history = []

    for epoch in range(num_epochs):
        model.train()
        total_train_loss = 0.0
        total_target_tokens = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model.bart_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            if loss is None:
                raise RuntimeError("The model did not return a training loss.")
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            target_tokens = labels.ne(-100).sum().item()
            total_train_loss += loss.item() * target_tokens
            total_target_tokens += target_tokens

        if total_target_tokens == 0:
            raise ValueError("Training loader is empty or contains no target tokens.")

        train_loss_history.append(total_train_loss / total_target_tokens)
        eval_loss_history.append(evaluate_model(model, eval_loader, device))

    return train_loss_history, eval_loss_history