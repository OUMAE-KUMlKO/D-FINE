"""Use C scoring content only for candidates newly promoted by C selection."""
import torch

from tools.c_score_content_transfer import CScoreContentTransfer


class CPromotedContentTransfer(CScoreContentTransfer):
    def _clear(self):
        super()._clear()
        self.promoted_mask = self.base_selected = None

    def _transfer(self, module, args, output):
        result = super()._transfer(module, args, output)
        pool = self.pool
        count = pool['selected_local'].shape[1]
        self.base_selected = pool['base_logits'].detach().amax(-1).argsort(
            dim=1, descending=True, stable=True)[:, :count]
        base_mask = torch.zeros_like(pool['selection_scores'], dtype=torch.bool)
        base_mask.scatter_(1, self.base_selected, True)
        self.promoted_mask = ~base_mask.gather(1, pool['selected_local'])
        self.last_stats.update(promoted_count=self.promoted_mask.sum(-1).cpu(),
                               promoted_mask=self.promoted_mask.cpu())
        if not self.enabled:
            return result
        self.new_content = torch.where(self.promoted_mask[..., None], self.new_content,
                                       self.original_content).detach()
        if not torch.equal(self.new_content[~self.promoted_mask], self.original_content[~self.promoted_mask]):
            raise RuntimeError('Queries also selected by base scores must keep their exact input content')
        self.output = dict(output, content=self.new_content)
        return self.output
