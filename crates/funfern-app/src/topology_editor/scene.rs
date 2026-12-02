//! The scene's settings: its physics, its materials, its regions' materials,
//! frames, volume sources and names, and its point sources.

use super::*;

impl TopologyEditor {
    pub fn set_physics(&mut self, physics: PhysicsModel) -> Result<(), String> {
        let previous = self.document.model.draft.physics;
        if previous == physics {
            return Ok(());
        }
        let materials = self
            .document
            .model
            .draft
            .materials
            .iter()
            .map(|material| {
                previous
                    .convert_material(physics, material)
                    .map_err(|error| {
                        format!("Could not convert material `{}`: {error}", material.name)
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.begin();
        self.document.model.draft.physics = physics;
        self.document.model.draft.materials = materials;
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn add_material(&mut self) -> Result<MaterialId, String> {
        if self.document.model.draft.materials.len() >= MAX_MATERIALS {
            return Err(format!("Maximum {MAX_MATERIALS} materials"));
        }
        let id = MaterialId(self.next_material);
        self.next_material = self
            .next_material
            .checked_add(1)
            .ok_or("Material IDs exhausted")?;
        // A new material that kept `default_medium`'s slate would be invisible
        // against the background it shares, so cycle a distinguishable palette.
        const COLORS: [[u8; 3]; 6] = [
            [77, 121, 164],
            [129, 98, 168],
            [67, 139, 112],
            [174, 113, 72],
            [153, 86, 111],
            [102, 130, 67],
        ];
        let mut material = Material::default_medium();
        material.id = id;
        material.name = format!("Material {}", id.0);
        material.color =
            COLORS[(id.0.saturating_sub(DEFAULT_MATERIAL.0 + 1) as usize) % COLORS.len()];
        self.begin();
        self.document.model.draft.materials.push(material);
        self.changed();
        self.commit();
        Ok(id)
    }

    pub fn update_material(&mut self, material: Material) -> Result<(), String> {
        if !material.valid() {
            return Err("Material settings are invalid".into());
        }
        let id = material.id;
        let candidate = self
            .document
            .model
            .draft
            .materials
            .iter_mut()
            .find(|candidate| candidate.id == id)
            .ok_or("Material no longer exists")?;
        if *candidate == material {
            return Ok(());
        }
        self.begin();
        *self
            .document
            .model
            .draft
            .materials
            .iter_mut()
            .find(|candidate| candidate.id == id)
            .unwrap() = material;
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn delete_material(&mut self, id: MaterialId) -> Result<(), String> {
        if id == DEFAULT_MATERIAL {
            return Err("The default material cannot be deleted".into());
        }
        if self
            .document
            .model
            .draft
            .regions
            .iter()
            .any(|region| region.material == id)
        {
            return Err("Material is assigned to a subdomain".into());
        }
        let index = self
            .document
            .model
            .draft
            .materials
            .iter()
            .position(|material| material.id == id)
            .ok_or("Material no longer exists")?;
        self.begin();
        self.document.model.draft.materials.remove(index);
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn set_region_material(
        &mut self,
        region: RegionId,
        material: MaterialId,
    ) -> Result<(), String> {
        self.require_material(material)?;
        let candidate = self
            .document
            .model
            .draft
            .regions
            .iter_mut()
            .find(|candidate| candidate.id == region)
            .ok_or("Region no longer exists")?;
        if candidate.material == material {
            return Ok(());
        }
        self.begin();
        self.document
            .model
            .draft
            .regions
            .iter_mut()
            .find(|candidate| candidate.id == region)
            .unwrap()
            .material = material;
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn set_region_frame_during_edit(
        &mut self,
        region: RegionId,
        frame: MaterialFrame,
    ) -> Result<(), String> {
        if !frame.valid() {
            return Err("Material frame is invalid".into());
        }
        let candidate = self
            .document
            .model
            .draft
            .regions
            .iter_mut()
            .find(|candidate| candidate.id == region)
            .ok_or("Region no longer exists")?;
        if candidate.frame != frame {
            candidate.frame = frame;
            self.changed();
        }
        Ok(())
    }

    pub fn set_region_frame(
        &mut self,
        region: RegionId,
        frame: MaterialFrame,
    ) -> Result<(), String> {
        self.begin();
        if let Err(error) = self.set_region_frame_during_edit(region, frame) {
            self.cancel();
            return Err(error);
        }
        self.commit();
        Ok(())
    }

    pub fn set_volume_source(
        &mut self,
        region: RegionId,
        source: Option<VolumeSource>,
    ) -> Result<(), String> {
        if self.document.model.draft.region(region).is_none() {
            return Err("Region no longer exists".into());
        }
        if source
            .as_ref()
            .is_some_and(|source| !source.valid() || source.region != region)
        {
            return Err("Volume source settings are invalid".into());
        }
        let mut sources = self.document.model.draft.volume_sources.clone();
        sources.retain(|candidate| candidate.region != region);
        if let Some(source) = source {
            if sources.len() >= MAX_VOLUME_SOURCES {
                return Err(format!("Maximum {MAX_VOLUME_SOURCES} volume sources"));
            }
            sources.push(source);
        }
        if sources == self.document.model.draft.volume_sources {
            return Ok(());
        }
        self.begin();
        self.document.model.draft.volume_sources = sources;
        self.changed();
        self.commit();
        Ok(())
    }

    /// Names a region, and with it its face; an empty name gives it back
    /// its default. One undoable edit.
    pub fn rename_region(&mut self, region: RegionId, name: &str) -> Result<(), String> {
        if self.document.model.draft.region(region).is_none() {
            return Err("That region no longer exists".into());
        }
        let name = name.trim();
        if name.chars().count() > REGION_NAME_LIMIT {
            return Err(format!(
                "A region name is at most {REGION_NAME_LIMIT} characters"
            ));
        }
        let names = &self.document.model.region_names;
        if names.get(&region).map(String::as_str) == Some(name).filter(|name| !name.is_empty())
            || (name.is_empty() && !names.contains_key(&region))
        {
            return Ok(());
        }
        self.begin();
        if name.is_empty() {
            self.document.model.region_names.remove(&region);
        } else {
            self.document
                .model
                .region_names
                .insert(region, name.to_owned());
        }
        self.changed();
        self.commit();
        Ok(())
    }

    pub fn set_point_source(&mut self, source: PointSource) -> Result<(), String> {
        self.begin();
        if let Err(error) = self.set_point_source_during_edit(source) {
            self.cancel();
            return Err(error);
        }
        self.commit();
        Ok(())
    }

    pub fn set_point_source_during_edit(&mut self, source: PointSource) -> Result<(), String> {
        // The region is not checked: preparation places the source by its
        // position, and the stored region is only carried for the file.
        if !source.valid() {
            return Err("Point source settings are invalid".into());
        }
        if self.document.model.source == source {
            return Ok(());
        }
        self.document.model.source = source;
        self.changed();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology_editor::test_support::*;

    /// A new material that reused the background's own colour would be invisible
    /// in the Materials overlay, which is what the overlay is for.
    #[test]
    fn added_materials_take_distinguishable_colours() {
        let mut editor = TopologyEditor::default();
        let background = editor.document.model.draft.materials[0].color;
        let mut seen = vec![background];
        for _ in 0..4 {
            let id = editor.add_material().unwrap();
            settle(&mut editor);
            let color = editor
                .document
                .model
                .draft
                .materials
                .iter()
                .find(|material| material.id == id)
                .unwrap()
                .color;
            assert!(
                !seen.contains(&color),
                "material {id:?} reused an existing colour {color:?}"
            );
            seen.push(color);
        }
    }

    /// A skin change converts every material or none: one law with nowhere
    /// settled to go (a signed χ₁ response) leaves the whole document where it
    /// was, while a Kerr law beside it would have carried.
    #[test]
    fn one_unconvertible_material_keeps_the_whole_skin() {
        let mut editor = TopologyEditor::default();
        let kerr_id = editor.add_material().unwrap();
        let signed_id = editor.add_material().unwrap();
        let find = |editor: &TopologyEditor, id| {
            editor
                .document
                .model
                .draft
                .materials
                .iter()
                .find(|material| material.id == id)
                .unwrap()
                .clone()
        };
        let mut kerr = find(&editor, kerr_id);
        kerr.mass_law.field = funfern_core::FieldLaw::Polynomial {
            chi1: funfern_core::ScalarField::constant(0.0),
            chi2: funfern_core::ScalarField::constant(0.8),
            amplitude_bound: None,
        };
        let kerr_law = kerr.mass_law.field.clone();
        editor.update_material(kerr).unwrap();
        let mut signed = find(&editor, signed_id);
        signed.mass_law.field = funfern_core::FieldLaw::Polynomial {
            chi1: funfern_core::ScalarField::constant(0.3),
            chi2: funfern_core::ScalarField::constant(0.0),
            amplitude_bound: Some(funfern_core::ScalarField::constant(0.5)),
        };
        editor.update_material(signed.clone()).unwrap();
        let with_signed = editor.document.model.draft.clone();
        let te = funfern_core::PhysicsModel::Electromagnetic {
            polarization: funfern_core::ElectromagneticPolarization::Te,
        };
        let error = editor.set_physics(te).unwrap_err();
        assert!(error.contains(&signed.name), "{error}");
        assert_eq!(editor.document.model.draft, with_signed);
        // Without it the Kerr material carries, law and all.
        editor.delete_material(signed_id).unwrap();
        editor.set_physics(te).unwrap();
        let carried = find(&editor, kerr_id);
        assert_eq!(carried.stiffness_law.field, kerr_law);
    }
}
