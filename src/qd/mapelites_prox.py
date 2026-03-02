from .mapelites import *

class MapElitesProxRepertoire(MapElitesRepertoire):
    # ------------------------------------------------------------------
    proximity_threshold: float=0.1
    # ------------------------------------------------------------------
    def add(self, #type:ignore
        batch_of_genotypes: PyTree,
        batch_of_fitnesses: jax.Array,
        batch_of_descriptors: jax.Array,
        batch_of_task_extra_scores: PyTree,
        batch_of_parents_infos: ParentData,
        key: jax.Array):

        if batch_of_fitnesses.ndim==2:
            N, K, _ = batch_of_descriptors.shape
            batch_of_genotypes, batch_of_parents_infos = jax.tree.map(
                lambda x: x[:,None].repeat(K, axis=1).reshape(N*K, *x.shape[1:]),
                [batch_of_genotypes, batch_of_parents_infos]
            )
            batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores = jax.tree.map(
                lambda x: x.reshape(N*K, *x.shape[2:]),
                [batch_of_fitnesses, batch_of_descriptors, batch_of_task_extra_scores]
            )

        k1, k2, k3 = jr.split(key, 3)

        batch_of_indices = get_cells_indices(batch_of_descriptors, self.centroids)

        num_centroids = self.centroids.shape[0]

        current_fitnesses = jnp.where(jr.bernoulli(k1, self.replace_probability, (num_centroids,)), -jnp.inf,  self.fitnesses)[batch_of_indices]

        addition_condition = batch_of_fitnesses >= current_fitnesses

        parents_centroids = self.centroids[batch_of_parents_infos.niche_ids]
        dist_to_parent = -jnp.linalg.norm(parents_centroids-batch_of_descriptors, axis=-1)

        batch_of_fitnesses = jnp.where(dist_to_parent<self.proximity_threshold, 
                                       batch_of_fitnesses,
                                       -jnp.inf)

        proximity_feature = jnp.where(dist_to_parent<self.proximity_threshold, jnp.exp(-dist_to_parent), 0.0)

        selection_features = jnp.stack([batch_of_fitnesses,
                                        proximity_feature,
                                        jr.uniform(k2, batch_of_fitnesses.shape)], axis=0)

        addition_condition = do_hierarchical_selection(addition_condition, 
                                                       selection_features,
                                                       batch_of_indices,
                                                       num_centroids)

        # assign fake position when relevant : num_centroids is out of bound
        batch_of_indices = jnp.where(
            addition_condition, batch_of_indices, num_centroids
        )

        # create new repertoire
        new_repertoire_genotypes = jax.tree.map(
            lambda repertoire_genotypes, new_genotypes: repertoire_genotypes.at[
                batch_of_indices
            ].set(new_genotypes),
            self.genotypes,
            batch_of_genotypes,
        )

        # compute new fitness and descriptors
        new_fitnesses = self.fitnesses.at[batch_of_indices].set(
            batch_of_fitnesses
        )
        new_descriptors = self.descriptors.at[batch_of_indices].set(
            batch_of_descriptors
        )

        # update extra scores
        new_task_extra_scores = jax.tree.map(
            lambda repertoire_scores, new_scores: repertoire_scores.at[
                batch_of_indices
            ].set(new_scores),
            self.task_extra_scores,
            batch_of_task_extra_scores if batch_of_task_extra_scores is not None else {},
        )

        discovered_niches = jnp.isinf(self.fitnesses) & ~jnp.isinf(new_fitnesses)
        updated_from = jnp.zeros_like(self.niche_ids).at[batch_of_indices].set(batch_of_parents_infos.niche_ids)
        is_updated = jnp.zeros(num_centroids, dtype=jnp.bool).at[batch_of_indices].set(True)

        niche_infos = NicheInfos(
            discovery_step=jnp.where(discovered_niches, self.step, self.niche_infos.discovery_step), #type:ignore
            discovery_from=jnp.where(discovered_niches, updated_from, self.niche_infos.discovery_from),
            last_addition_step=jnp.where(is_updated, self.step, self.niche_infos.last_addition_step), #type:ignore
            last_addition_from=jnp.where(is_updated, updated_from, self.niche_infos.last_addition_from)
        )

        new_parents_infos = jax.tree.map(lambda a, b: a.at[batch_of_indices].set(b),
                                         self.parents_infos,
                                         batch_of_parents_infos)
        
        new_ages = jnp.where(~jnp.isinf(new_fitnesses), (self.genotype_infos.age+1).at[batch_of_indices].set(1), 0)
        new_fitnesses = jnp.where(new_ages>self.max_age, -jnp.inf, new_fitnesses)
        new_fitnesses = jnp.where(jr.bernoulli(k3, self.extinction_probability, new_fitnesses.shape), -jnp.inf, new_fitnesses)

        new_genotype_infos = GenotypeInfos(generation=self.genotype_infos.generation.at[batch_of_indices].set(batch_of_parents_infos.infos.generation+1),
                                           age=new_ages)

        new_repertoire = self.replace(
            genotypes=new_repertoire_genotypes,
            fitnesses=new_fitnesses,
            descriptors=new_descriptors,
            task_extra_scores=new_task_extra_scores,
            parents_infos=new_parents_infos,
            niche_infos=niche_infos,
            step=self.step+1,
            genotype_infos=new_genotype_infos
        )

        discovered_new_niches = addition_condition & jnp.isinf(self.fitnesses)[batch_of_indices]
        update_infos = UpdateInfos(added=addition_condition, 
                                   discovered_new_niches=discovered_new_niches,
                                   added_where=batch_of_indices)

        return new_repertoire, update_infos

    # ------------------------------------------------------------------

    @classmethod
    def init_default(cls, 
                     genotype, 
                     centroids, 
                     task_extra_score, 
                     max_age: int|float=1e10,
                     replace_probability: float=0.0,
                     extinction_probability: float=0.0,
                     proximity_threshold: float=0.1,
                     **kwargs):

        return super().init_default(genotype=genotype, 
                                    centroids=centroids, 
                                    task_extra_score=task_extra_score, 
                                    max_age=max_age, 
                                    replace_probability=replace_probability,
                                    extinction_probability=extinction_probability, 
                                    proximity_threshold=proximity_threshold, 
                                    **kwargs)